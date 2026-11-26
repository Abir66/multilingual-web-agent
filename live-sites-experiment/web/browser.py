"""Browser helpers: launch, select an <option>, wait for the page, consent walls, ad blocking.

launch / new_context / select_option are from SeeAct (OSU NLP Group, OpenRAIL-S, see
LICENSE-SeeAct); the rest is ours.
"""
import re
from difflib import SequenceMatcher
from urllib.parse import urlparse

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; WOW64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/109.0.0.0 Safari/537.36")


async def launch(playwright, headless=False, args=None):
    return await playwright.chromium.launch(traces_dir=None, headless=headless,
                                            executable_path=None, args=args)


async def new_context(browser, viewport):
    return await browser.new_context(storage_state=None, user_agent=USER_AGENT, viewport=viewport,
                                     locale=None, record_har_path=None, record_video_dir=None,
                                     geolocation=None)


def remove_extra_eol(text):
    text = text.replace('\n', ' ')
    return re.sub(r'\s{2,}', ' ', text)


async def select_option(selector, value):
    """Pick the <option> whose "value text" is most similar to `value`."""
    best_option = [-1, "", -1]
    cnt = await selector.locator("option").count()
    for i in range(cnt):
        option_element = selector.locator("option").nth(i)
        option_text = await option_element.inner_text()
        option_value = await option_element.get_attribute("value")
        combined_text = f"{option_value} {option_text}"
        similarity = SequenceMatcher(None, combined_text, value).ratio()
        if similarity > best_option[2]:
            best_option = [i, combined_text, similarity]
    await selector.select_option(index=best_option[0], timeout=10000)
    return remove_extra_eol(best_option[1]).strip()


async def wait_for_dom_settle(page, min_nodes, timeout_ms=20000, poll_ms=500):
    """Wait until the element count stops growing (seen twice in a row, and >= min_nodes).
    Returns the last count. JS-heavy pages report "loaded" while still nearly empty."""
    prev, stable, waited = -1, 0, 0
    while waited < timeout_ms:
        try:
            n = await page.evaluate("document.querySelectorAll('*').length")
        except Exception:
            # the page navigated mid-poll (e.g. a redirect): wait for the new document
            try:
                await page.wait_for_load_state("domcontentloaded", timeout=10000)
            except Exception:
                pass
            await page.wait_for_timeout(poll_ms)
            waited += poll_ms
            prev, stable = -1, 0
            continue
        if n >= min_nodes and n == prev:
            stable += 1
            if stable >= 2:
                return n
        else:
            stable = 0
        prev = n
        await page.wait_for_timeout(poll_ms)
        waited += poll_ms
    return prev


# ---- consent / cookie walls: clicked once, before the agent's first look -----------------
_CONSENT_CONTAINERS = ["#cmpwrapper", "#cmpbox", "[id*='cmp']", "[class*='cmp']",
                       "[class*='consent']", "[id*='consent']", "[class*='cookie']",
                       "[id*='cookie']", "div[role='dialog']", "dialog"]
_CONSENT_CONTROLS = ["button", "a", "a[role='button']", "input[type='submit']", "[role='button']"]
CONSENT_SELECTORS = [f"{c} {b}" for c in _CONSENT_CONTAINERS for b in _CONSENT_CONTROLS]
# Latin/Cyrillic words are matched as whole words ("ok" must not match "cookie").
CONSENT_WORDS = ("accept", "agree", "allow", "got it", "i agree", "ok", "alle akzeptieren",
                 "akzeptieren", "zustimmen", "aceptar", "aceito", "aceitar", "principio",
                 "согласен", "فقط",
                 "সম্মত", "स्वीकार",
                 "同意", "接受", "accepter", "accetta")


def _consent_label_matches(label):
    for w in CONSENT_WORDS:
        if re.search(r"[A-Za-zЀ-ӿ]", w):        # script with word boundaries
            if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", label):
                return True
        elif w in label:                                    # CJK / Indic / Arabic
            return True
    return False


async def dismiss_consent(page, timeout_ms=2500):
    """Click one visible accept/agree control inside a consent container. Returns 1 if it
    clicked, 0 if not, -1 if the click navigated away (then it goes back)."""
    n = 0
    for sel in CONSENT_SELECTORS:
        try:
            loc = page.locator(sel)
            count = min(await loc.count(), 12)
        except Exception:
            continue
        for i in range(count):
            try:
                b = loc.nth(i)
                if not await b.is_visible(timeout=0):
                    continue
                label = ((await b.inner_text(timeout=500)) or "").strip().lower()
                if not label:
                    label = ((await b.get_attribute("aria-label")) or "").strip().lower()
                if not label or len(label) > 40:
                    continue
                if not _consent_label_matches(label):
                    continue
                try:                                         # never follow a real link
                    href = await b.get_attribute("href")
                except Exception:
                    href = None
                if href and not href.startswith("#") and not href.lower().startswith("javascript:"):
                    continue
                before_url = page.url
                await b.click(timeout=timeout_ms)
                n += 1
                await page.wait_for_timeout(600)
                if page.url != before_url:
                    try:
                        await page.go_back(wait_until="domcontentloaded", timeout=15000)
                        await page.wait_for_timeout(400)
                    except Exception:
                        pass
                    if page.url != before_url:
                        try:
                            await page.goto(before_url, wait_until="domcontentloaded", timeout=20000)
                        except Exception:
                            pass
                    return -n
                return n
            except Exception:
                continue
    return n


# ---- ad blocking: ad-serving hosts only (no analytics, no CDNs, nothing of the site) ------
AD_HOSTS = (
    "googlesyndication.com", "doubleclick.net", "googleadservices.com", "adservice.google.com",
    "amazon-adsystem.com", "adnxs.com", "criteo.com", "criteo.net", "taboola.com",
    "outbrain.com", "pubmatic.com", "rubiconproject.com", "openx.net", "casalemedia.com",
    "smartadserver.com", "teads.tv",
)


def _is_ad(url):
    try:
        host = urlparse(url).hostname or ""
    except Exception:
        return False
    return any(host == h or host.endswith("." + h) for h in AD_HOSTS)


async def install_ad_blocking(context, counter):
    """Abort requests to AD_HOSTS; count them in counter["n_ads_blocked"] / ["ad_hosts"]."""
    async def handler(route):
        req = route.request
        if _is_ad(req.url):
            counter["n_ads_blocked"] += 1
            host = urlparse(req.url).hostname or "?"
            counter["ad_hosts"][host] = counter["ad_hosts"].get(host, 0) + 1
            try:
                await route.abort()
                return
            except Exception:
                pass
        try:
            await route.continue_()
        except Exception:
            pass

    await context.route("**/*", handler)


# ---- interstitial detector: records (does not fix) a full-screen ad over the page ---------
INTERSTITIAL_FRAGMENTS = ("google_vignette", "gdpr-consent", "aswift", "interstitial")

_OVERLAY_JS = """() => {
  const vw = innerWidth, vh = innerHeight, area = vw * vh;
  let worst = null;
  for (const el of document.querySelectorAll('iframe, div[id*="vignette"], div[class*="interstitial"]')) {
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) continue;
    const cov = (Math.min(r.right, vw) - Math.max(r.left, 0)) *
                (Math.min(r.bottom, vh) - Math.max(r.top, 0));
    if (cov <= 0) continue;
    const frac = cov / area;
    const st = getComputedStyle(el);
    const z = parseInt(st.zIndex) || 0;
    const fixed = st.position === 'fixed' || st.position === 'absolute';
    if (frac >= 0.5 && (fixed || z > 100)) {
      const cand = {frac: +frac.toFixed(3), z, tag: el.tagName.toLowerCase(),
                    src: (el.getAttribute('src') || '').slice(0, 120),
                    id: (el.id || '').slice(0, 60)};
      if (!worst || cand.frac > worst.frac) worst = cand;
    }
  }
  return worst;
}"""


async def detect_interstitial(page):
    """A dict describing a page-covering ad (URL fragment and/or big overlay), or None."""
    out = {}
    try:
        url = page.url or ""
        frag = next((f for f in INTERSTITIAL_FRAGMENTS if f in url), None)
        if frag:
            out["url_fragment"] = frag
    except Exception:
        pass
    try:
        ov = await page.evaluate(_OVERLAY_JS)
        if ov:
            out["overlay"] = ov
    except Exception:
        pass
    return out or None
