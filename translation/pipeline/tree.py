"""How an inline phrase that spans several tags is sent to the model and put back.

The phrase is sent as nested numbered groups, e.g. `[1 Buy [2 cheap flights] now]`, where each
group stands for one tag. The model may move a group among its neighbours (word order can
differ between languages) but never into another group. The tags themselves never go to the
model: they stay here and are written back unchanged when the page is rebuilt.
"""
import re

CLOSE = "]"
TOKEN = re.compile(r"\[(\d+)\s|\]")


class Piece:
    """One node in the sent tree: an element wrapper or a text slot."""
    __slots__ = ("uid", "node", "children", "text", "tail", "lead")

    def __init__(self, uid, node, text=None):
        self.uid = uid
        self.node = node          # the source Node, for its verbatim tag bytes
        self.children = []
        self.text = text          # source text, for a <text> node only
        self.tail = ""            # source bytes between this node and the next
        self.lead = ""            # source bytes before this node's first child


def _outer(node):
    start = node.open_span[0]
    end = node.close_span[1] if node.close_span else node.open_span[1]
    return start, end


def build_subtree(run_nodes, source_html):
    """One segment -> (sent_text, pieces_by_uid, roots, span). `span` is the byte range rebuilt."""
    counter = [0]
    by_uid = {}

    def walk(node):
        uid = counter[0]
        counter[0] += 1
        text = None
        if node.tag == "text" and node.text_span:
            text = source_html[node.text_span[0]:node.text_span[1]]
        piece = Piece(uid, node, text)
        by_uid[uid] = piece
        if text is None:
            piece.children = [walk(child) for child in node.children]
            _record_gaps(piece, node, source_html)
        return piece

    roots = [walk(node) for node in run_nodes]
    _record_sibling_gaps(roots, source_html, None)
    span = (_outer(roots[0].node)[0], _outer(roots[-1].node)[1])
    return _render(roots), by_uid, roots, span


def _record_gaps(piece, node, source_html):
    """Bytes inside one element that belong to no child (kept so a rebuild is byte-exact)."""
    open_end = node.open_span[1]
    if not piece.children:
        if node.close_span:
            piece.lead = source_html[open_end:node.close_span[0]]
        return
    piece.lead = source_html[open_end:_outer(piece.children[0].node)[0]]
    close_start = node.close_span[0] if node.close_span else _outer(node)[1]
    _record_sibling_gaps(piece.children, source_html, close_start)


def _record_sibling_gaps(pieces, source_html, end_boundary):
    for index, piece in enumerate(pieces):
        piece_end = _outer(piece.node)[1]
        if index + 1 < len(pieces):
            piece.tail = source_html[piece_end:_outer(pieces[index + 1].node)[0]]
        elif end_boundary is not None:
            piece.tail = source_html[piece_end:end_boundary]


def _render(roots):
    out = []

    def emit(piece):
        out.append(f"[{piece.uid} ")
        if piece.text is not None:
            out.append(piece.text)
        else:
            for child in piece.children:
                emit(child)
        out.append(CLOSE)

    for piece in roots:
        emit(piece)
    return "".join(out)


def parse(text):
    """Parse a returned tree into nested (uid, children, text-chunks). None if malformed."""
    stack = [("#root", [], [])]
    position = 0
    for match in TOKEN.finditer(text):
        chunk = text[position:match.start()]
        if chunk:
            stack[-1][2].append(chunk)
        position = match.end()
        if match.group(0) == CLOSE:
            if len(stack) == 1:
                return None          # close without open
            node = stack.pop()
            stack[-1][1].append(node)
        else:
            stack.append((int(match.group(1)), [], []))
    tail = text[position:]
    if tail:
        stack[-1][2].append(tail)
    if len(stack) != 1:
        return None                  # unclosed wrapper
    # Only whitespace may sit between the roots: other text belongs to no id.
    if "".join(stack[0][2]).strip():
        return None
    return stack[0][1]


def validate(returned, by_uid, roots):
    """(ok, reason): same ids, same parents, order free."""
    seen = []

    def parent_of(nodes, parent):
        for uid, children, chunks in nodes:
            seen.append(uid)
            piece = by_uid.get(uid)
            if piece is None:
                return f"unknown id {uid}"
            expected = piece.node.parent
            actual = by_uid[parent].node if parent is not None else None
            if parent is None:
                if not any(r.uid == uid for r in roots):
                    return f"id {uid} moved to the top of the run"
            elif expected is not actual:
                return f"id {uid} changed parent"
            if piece.text is not None:
                if children:
                    return f"id {uid} is a text slot but came back with children"
            else:
                problem = parent_of(children, uid)
                if problem:
                    return problem
        return None

    problem = parent_of(returned, None)
    if problem:
        return False, problem
    if len(seen) != len(set(seen)):
        return False, "an id came back more than once"
    if sorted(seen) != sorted(by_uid):
        missing = sorted(set(by_uid) - set(seen))
        extra = sorted(set(seen) - set(by_uid))
        return False, f"ids missing {missing[:3]} extra {extra[:3]}"
    return True, ""


def _open_tag(node, source_html, attribute_patches):
    """The element's own start tag, with any translated attribute values swapped in."""
    start, end = node.open_span
    tag = source_html[start:end]
    inside = [p for p in attribute_patches if start <= p[0] and p[1] <= end]
    for patch_start, patch_end, value in sorted(inside, key=lambda item: -item[0]):
        tag = tag[:patch_start - start] + value + tag[patch_end - start:]
    return tag


def rebuild(returned, by_uid, source_html, roots, attribute_patches=()):
    """HTML for the segment: original tag bytes verbatim, in the returned order."""
    out = []

    def emit(uid, children, chunks):
        piece = by_uid[uid]
        node = piece.node
        out.append(_open_tag(node, source_html, attribute_patches))
        if piece.text is not None:
            out.append("".join(chunks))
        else:
            out.append(piece.lead)
            if children:
                _emit_sequence(children, emit, by_uid, out,
                               [child.uid for child in piece.children])
        if node.close_span:
            out.append(source_html[node.close_span[0]:node.close_span[1]])

    _emit_sequence(returned, emit, by_uid, out, [piece.uid for piece in roots])
    return "".join(out)


def _emit_sequence(nodes, emit, by_uid, out, original_order):
    """Emit siblings, each carrying its original trailing gap."""
    reordered = [node[0] for node in nodes] != original_order
    for index, node in enumerate(nodes):
        emit(*node)
        piece = by_uid[node[0]]
        gap = piece.tail
        # A reordered sequence needs a separator where the source had none.
        if reordered and not gap and index < len(nodes) - 1:
            previous = out[-1][-1:] if out and out[-1] else ""
            gap = "" if previous.isspace() else " "
        if index == len(nodes) - 1 and reordered:
            gap = piece.tail
        out.append(gap)


def order_spec(returned):
    """A returned tree's shape as a compact string: "1(2),0" = id 1 holding 2, then id 0."""
    def part(node):
        uid, children, _ = node
        if not children:
            return str(uid)
        return f"{uid}({','.join(part(child) for child in children)})"
    return ",".join(part(node) for node in returned)


def _split_top(spec):
    out, depth, start = [], 0, 0
    for i, ch in enumerate(spec):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(spec[start:i])
            start = i + 1
    out.append(spec[start:])
    return [piece for piece in out if piece]


def tree_from_spec(spec, texts):
    """Rebuild a tree from an order spec, taking each text slot from `texts`."""
    def part(piece):
        if "(" in piece:
            uid = int(piece[:piece.index("(")])
            inner = piece[piece.index("(") + 1:piece.rindex(")")]
            return uid, [part(child) for child in _split_top(inner)], []
        uid = int(piece)
        return uid, [], [texts.get(uid, "")]
    return [part(piece) for piece in _split_top(spec)]


def shape_of(sent):
    """(parent_of, text_uids, root_uids) of a sent skeleton."""
    tree = parse(sent)
    if tree is None:
        raise ValueError("own skeleton does not parse")
    parent_of, text_uids = {}, set()
    roots = [uid for uid, _children, _chunks in tree]

    def walk(nodes, parent):
        for uid, children, _chunks in nodes:
            parent_of[uid] = parent
            if children:
                walk(children, uid)
            else:
                text_uids.add(uid)   # a text slot, or an empty wrapper: both stay childless

    walk(tree, None)
    return parent_of, text_uids, roots


def validate_shape(returned, shape):
    """(ok, reason) against a sent skeleton: same ids, same parents, order free."""
    parent_of, text_uids, roots = shape
    seen = []

    def walk(nodes, parent):
        for uid, children, _chunks in nodes:
            seen.append(uid)
            if uid not in parent_of:
                return f"unknown id {uid}"
            if parent_of[uid] != parent:
                return (f"id {uid} changed parent"
                        if parent is not None or uid not in roots
                        else f"id {uid} moved to the top of the segment")
            if uid in text_uids and children:
                return f"id {uid} is a text slot but came back with children"
            problem = walk(children, uid)
            if problem:
                return problem
        return None

    problem = walk(returned, None)
    if problem:
        return False, problem
    if len(seen) != len(set(seen)):
        return False, "an id came back more than once"
    if sorted(seen) != sorted(parent_of):
        missing = sorted(set(parent_of) - set(seen))
        extra = sorted(set(seen) - set(parent_of))
        return False, f"ids missing {missing[:3]} extra {extra[:3]}"
    return True, ""


def slot_texts(returned, text_uids):
    """The text of every slot in a returned tree, keyed by id."""
    found = {}

    def walk(nodes):
        for uid, children, chunks in nodes:
            if uid in text_uids:
                found[uid] = "".join(chunks)
            else:
                walk(children)

    walk(returned)
    return found
