# -*- coding: utf-8 -*-
# Copyright (c) 2024 OSU Natural Language Processing Group
#
# Licensed under the OpenRAIL-S License; see LICENSE-SeeAct in this folder.
# Taken from SeeAct (github.com/OSU-NLP-Group/SeeAct), file mind2web/data_utils.py: only the
# functions get_candidates_from_html() reaches, in the form Python used at run time (that file
# defines clean_text twice; the second one wins and is the one kept). Two local changes from the
# runs are kept: clean_tree() never detaches the root element, and the output is serialised with
# encoding="unicode".
"""Page HTML -> the pruned HTML the agent shows the model, plus the candidate elements."""
import copy
import json
import re

from lxml import etree


def is_clickable(node):
    clickable_tags = {
'a',
'button',
'input',
'select',
'option',
'label',
'area',
'details',
'summary',
'optgroup',
'map',
'fieldset',
'legend',
"textarea",
"li",
"td",
"img",
"svg",
'dialog'
    }
    clickable_roles = {
        "button",
        "link",
        "checkbox",
        "searchbox",
        "menuitem",
        "option",
        "radio",
        "tab",
        "combobox",
        "treeitem",
        "listbox"
    }
    return (
        node.attrib.get("is_clickable", "")=="true"
        or node.tag in clickable_tags
        or node.attrib.get("role", "") in clickable_roles
    )

def cmp_bounding_box(target_position, bounding_box):
    return (
        (all([z==-1 for z in bounding_box]) and target_position[0]<0 and target_position[1]<0)
        or 
        (all([z>=0 for z in bounding_box])
        and target_position[0] >= bounding_box[0]
        and target_position[0] <= bounding_box[0]+bounding_box[2]
        and target_position[1] >= bounding_box[1]
        and target_position[1] <= bounding_box[1]+bounding_box[3])
    )

def get_single_node_repr(node):
    if node is None:
        return ""
    node_texts = []
    for attrib_k in salient_attributes:
        if not (
            attrib_k in {"role", "type"}
            or (attrib_k == "alt" and node.attrib.get(attrib_k, "").lower() in {"placeholder", "default"})
        ):
            text = clean_text(node.attrib.get(attrib_k, ""))
            if text and text not in node_texts:
                node_texts.append(f"{attrib_k}: {text}")
    if node.tag == "input":
        text = clean_text(node.attrib.get("id", ""))
        if text and text not in node_texts:
            node_texts.append(text)
    class_text = node.attrib.get("class", "")
    if class_text:
        icon_texts = re.findall(r"\S*icon\S*", class_text, re.IGNORECASE)
        for text in icon_texts:
            text = clean_text(text)
            if text and text not in node_texts:
                node_texts.append(text)
    for child in node.getchildren():
        if child.tag=="text" and child.text is not None:
            text = clean_text(child.text)
            if text and text not in node_texts:
                node_texts.append(text)
    node_texts = [text for text in node_texts if text]
    return ". ".join(node_texts)

def is_visible(node):
    bounding_box_rect = node.attrib.get("bounding_box_rect", "-1,-1,-1,-1").split(",")
    return (
            float(bounding_box_rect[0]) >= 0
            and float(bounding_box_rect[1]) >= 0
            and (float(bounding_box_rect[2]) > 1
            or float(bounding_box_rect[3]) > 1)
    )

# get candidates that meet the following requirements
# 1. is visible
# 2. is clickable or
#    is a meaningful leaf text node and not covered by previous clickable
#    1. contains text as child
#    2. has meaningful attributes
def set_candidates(node, clickable_in_ancestor=None):
    all_candidates = []
    children = node.getchildren()
    node_box = [float(x.strip()) for x in node.attrib.get("bounding_box_rect", "-1, -1, -1, -1").split(",")]
    node_position = [node_box[0]+node_box[2]/2, node_box[1]+node_box[3]/2]
    if is_visible(node) and (
        is_clickable(node)
        or clickable_in_ancestor is None
        or not cmp_bounding_box(node_position, clickable_in_ancestor)
    ):
        node_repr = get_node_repr_with_context(node)
        if (
            len(node_repr["self"])>0
            or (is_clickable(node) and any([len(c)>0 for c in node_repr["children"]]))
            or len(node_repr["children"])>1
        ):
            node.set("data_pw_testid_buckeye_candidate", "1")
            all_candidates.append(node_repr)
    if is_clickable(node):
        clickable_in_ancestor = node_box
    for child in children:
        if child.tag == "text":
            continue
        all_candidates += set_candidates(child, clickable_in_ancestor)
    return all_candidates

salient_attributes = {
    'alt',
    'aria_description',
    'aria_label',
    'aria_role',
    'input_checked',
    'input_value',
    'label',
    'name',
    'option_selected',
    'placeholder',
    'role',
    'text_value',
    'title',
    'type',
    'value'
}

def clean_text(text):
    if text is None:
        return ""
    text = re.sub(r"\s+", " ", text)
    text = text.replace('\n', ' ').strip()
    text = text.replace('   ',' ').strip()
    return text

def get_descendants(node, max_depth, current_depth=0):
    if current_depth > max_depth:
        return []

    descendants = []
    for child in node:
        descendants.append(child)
        descendants.extend(get_descendants(child, max_depth, current_depth + 1))

    return descendants

def clean_tree(dom_tree, all_candidate_ids):
    new_tree = copy.deepcopy(dom_tree)
    for node in new_tree.xpath("//*")[::-1]:
        if(node.text):
            node.text = clean_text(node.text)
        if (node.text and len(node.text.strip())>200):
            node.text = node.text[:100]
        # check if node have salient attributes
        if node.tag == "input" :
            continue
        if "backend_node_id" not in node.attrib:
            # the root element has no parent, so there is nothing to detach it from
            if node.getparent() is not None:
                node.getparent().remove(node)
        for attr in node.attrib:
            if attr == "class" and node.attrib[attr] and node.tag=="svg":
                icon_texts = re.findall(r"\S*icon\S*", node.attrib[attr], re.IGNORECASE)
                icon_texts = [clean_text(text) for text in icon_texts]
                icon_texts = [text for text in icon_texts if text]
                if icon_texts:
                    node.attrib[attr] = " ".join(icon_texts)
                else:
                    node.attrib.pop(attr)
            elif (node.tag=="div" and attr=="class" and node.attrib[attr] and "select" in node.attrib.get("class", "")):
                node.attrib[attr] = "selector"
                
            elif attr in salient_attributes:
                if not (
                    (attr == "role" and node.attrib.get(attr, "") in {"presentation", "none", "link"})
                    or (attr == "type" and node.attrib.get(attr, "") == "hidden")
                ):
                    value = clean_text(node.attrib[attr])
                    if value != "":
                        node.attrib[attr] = value
                    else:
                        node.attrib.pop(attr)
                elif attr == "type" and node.attrib.get(attr, "") == "hidden" and not (node.text and len(node.text.strip())>0):
                    # remove node if hidden
                    if node.getparent() is not None:
                        node.getparent().remove(node)
                    
                else:
                    node.attrib.pop(attr)
            elif attr != "backend_node_id":
                node.attrib.pop(attr)
        if node.tag == "text":
            value = clean_text(node.text)
            if len(value) > 0:
                node.text = value
            else:
                if not is_clickable(node) and not (node.text and len(node.text.strip())>0):
                    if node.getparent() is not None:
                        node.getparent().remove(node)
        elif (
            node.attrib.get("backend_node_id", "") not in all_candidate_ids
            and len(node.attrib) == 1
            and not any([x.tag == "text" for x in node.getchildren()])
            and node.getparent() is not None
            and len(node.getchildren()) <= 1
            and not (node.text and len(node.text.strip())>0)
        ):
            # insert all children into parent
            for child in node.getchildren():
                node.addprevious(child)
            node.getparent().remove(node)
    return new_tree



def get_node_repr_with_context(node):
    self_repr = get_single_node_repr(node)
    parent_repr = get_single_node_repr(node.getparent())
    children_repr = [get_single_node_repr(child) for child in get_descendants(node, 5) if child.tag!="text"]
    children_repr = [child_repr for child_repr in children_repr if child_repr]
    attributes = dict(node.attrib)
    return {
        "tag": node.tag,
        "self": self_repr,
        "parent": parent_repr,
        "children": children_repr,
        "attributes": attributes
    }


def get_candidates_from_html(html_data):
    html_data = html_data.encode('utf-8', errors='ignore').decode('utf-8')
    dom_tree = etree.HTML(html_data)
    candidates = set_candidates(dom_tree, None)
    candidates = dom_tree.xpath(f'//*[@data_pw_testid_buckeye_candidate]')
    candidates = [{"tag": x.tag, "attributes": dict(x.attrib)} for x in candidates]
    all_candidate_ids =  [c["attributes"]["backend_node_id"] for c in candidates]
    dom_tree = clean_tree(dom_tree, all_candidate_ids)
    for c in candidates:
        c["backend_node_id"] = c["attributes"]["backend_node_id"]
        c["attributes"] = json.dumps(c["attributes"])

    # encoding="unicode": keep non-Latin text as characters, not &#NNNN; codes.
    cleaned_html = etree.tostring(dom_tree, encoding="unicode")

    return cleaned_html, candidates
