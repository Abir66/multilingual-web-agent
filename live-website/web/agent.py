# -*- coding: utf-8 -*-
# Based on SeeActAgent from SeeAct (github.com/OSU-NLP-Group/SeeAct),
# Copyright (c) 2024 OSU Natural Language Processing Group, OpenRAIL-S License (see LICENSE-SeeAct).
# Trimmed to the text-only path the live runs used; the prompt and observation are unchanged.
"""The live web agent: reads the page HTML, asks the model for one action, performs it.

    agent = SeeActAgent(task, website, save_file_dir, dump_dir, action_timeout_ms=8000)
    await agent.start(headless=True)
    pred = await agent.predict(client)      # client.complete(messages) -> str (see llm.py)
    rc = await agent.execute(pred)          # 0 = done, 1 = the browser could not do it
    await agent.stop()

Every step writes the exact messages sent and the parsed answer to dump_dir
(messages.json, result_ret.json); run.py copies them into steps/step_NN/.
"""
import json
import logging
import os
import re
from asyncio import sleep
from datetime import datetime

from bs4 import BeautifulSoup, NavigableString
from playwright.async_api import async_playwright

from .browser import launch, new_context, select_option
from .dom import get_candidates_from_html


def clean_text(text):
    if text is None:
        return ""
    text = re.sub(r"\s+", " ", text)
    text = text.replace('\n', ' ').strip()
    text = text.replace('   ', ' ').strip()
    text = text.replace('backend_node_id', '__id')
    return text


def generate_prompt_system2():
    """The system prompt (unchanged from the runs)."""
    return """You are an AI web agent that navigates webpages step by step to fulfill a user’s task.
Instead of seeing a screenshot, you receive the entire HTML of the current page. Each HTML element
may contain an attribute 'backend_node_id' named '__id' that uniquely identifies that element.

Your objective:
1. Read and understand the user’s task (their end goal).
2. Analyze the provided HTML structure thoroughly.
3. Consider the previously taken actions to avoid repeating or contradicting them.
4. Propose exactly one next action (CLICK, SELECT, TYPE, PRESS ENTER, GO BACK, or TERMINATE) to
   move closer to completing the task.

Key Points & Rules:

(1) Single-Step Actions
   - You must only propose one action at each step. This action can be:
       - CLICK: Click a specific element (identified by its 'backend_node_id').
       - SELECT: Select an option from a dropdown menu (identified by its 'backend_node_id'). 
                 The VALUE must match the exact <option> content (value + inner text).
       - TYPE: Type text into an input field or text area. You must specify the 'backend_node_id'
               of the element receiving the input and the text to type in the VALUE field.
       - PRESS ENTER: Press Enter (usually to confirm a typed input). Typically used immediately
                      after TYPE if the context indicates a form submission or search bar.
                      VALUE must be "1".
       - GO BACK: Return to the PREVIOUS page, exactly as the browser's back button does.
                  Use this whenever the task says to go back or to return to an earlier page -
                  for example after opening a search result or a headline, when you must
                  return to the list to open another one. Do NOT hunt for an on-page "back"
                  link, a breadcrumb or the site logo: those may not exist, and on an external
                  page they may lead somewhere else entirely. GO BACK targets no element, so
                  set ELEMENT to "1" and VALUE to "None", exactly as TERMINATE does. Never
                  leave the ELEMENT field blank.
       - TERMINATE: End the entire navigation if the task is complete or cannot be safely done.

(2) Handling Typed Inputs
   - If your last action was TYPE (e.g., typing a search query into a text box), the next action
     often must be PRESS ENTER to confirm the input, unless the HTML or task suggests a different
     flow (like pressing a separate “Search” button).
   - When typing search queries, use a concise or broad keyword from the user’s goal rather than
     the entire task text, if that is more practical.

(3) Selection from Dropdowns
   - For SELECT actions, the ELEMENT must be the <select> tag’s 'backend_node_id'.
   - The VALUE must exactly reflect an <option> element’s “value” attribute and its visible text
     (innerText) joined together. For example, if the HTML is:
         <select backend_node_id="12345">
           <option value="highest-rated">Best Rated</option>
         </select>
     Then VALUE must be: "highest-rated Best Rated".
   - If you see a custom “selector” element (e.g., <div class="selector">) used instead of
     <select>/<option>, you may need two clicks:
       - First CLICK on the main “selector” element.
       - Then CLICK on the specific option element that appears.

(4) Interpreting the HTML
   - Use the HTML structure, including text content and attributes (class, id, data-*), to pinpoint
     your target. The 'backend_node_id' is the unique identifier for performing an action.
   - Ensure no contradictory or duplicate node IDs. Use textual clues (innerText) and relevant
     attributes to confirm the correct element.

(5) Avoiding Sponsored/Ads
   - If the user’s task involves selecting products or search results, be mindful of any elements
     labeled as sponsored or advertisements. Look for text or attributes suggesting "Sponsored",
     "Ad", "স্পনসরড", "Gesponsert", etc.
   - Skip these elements in favor of non-sponsored results.

(6) Committing to Logical Steps
   - Only propose actions that make sense for the user’s goal.
   - Avoid:
       - Logging in or signing up (no personal data submission).
       - Random or irrelevant clicks outside the user’s objective.
   - Stop (TERMINATE) if:
       - The task is complete.
       - The requested action is not possible, or is unsafe.

(7) Output Format
   - You must produce your final decision in JSON while following the exact format (no extra text):
     
     ***JSON Output FORMAT***
     {
       "thoughts": "<reasoning and logic>",
       "tag": "<element tag>",
       "element": "<backend_node_id or '1'>",
       "action": "<CLICK / SELECT / TYPE / PRESS ENTER / GO BACK / TERMINATE>",
       "value": "<text or 'None'>",
       "merged_action": "<element description> -> <action> : <value>",
       "summary": "<past-tense summary of the action>"
     }
   
   - Return strictly this JSON—no additional commentary.
   - The “thoughts” field can contain your internal reasoning, but do not output anything outside of
     the JSON structure.

(8) Tie to Previous Actions
   - You receive a history of previously taken actions. 
   - Check that you are not repeating a step. For instance, if you typed in a search box, you may
     need to press Enter next if it makes sense.

(9) Handling Rating/Sorting Requirements
   - If the user specifically requests a product with the “highest rating” or “best rated”, you must
     first check the HTML for any sorting filters or rating options. If such a filter exists:
       1. Use SELECT (or CLICK, if it’s a custom component) to apply the rating or sorting filter.
       2. Only after applying this filter, proceed to pick the product from the (filtered/sorted) list.
   - If no relevant filter is found in the HTML, you may proceed by scanning for the item with
     the largest rating information (stars, rating text, or similar). But always attempt to follow
     the user’s sorting/filter requirement if possible.

Remember:
- One step at a time.
- Use the 'backend_node_id' from the HTML for any element you operate on.
- If in doubt or if the user’s request is not feasible, choose TERMINATE with a short reason.
- Return only the JSON block in the required format with your final decision (no additional text).

Good luck!
"""


def generate_prompt_user2(confirmed_task, previous_actions, last_job_gpt, cleaned_html):
    """The user message (unchanged from the runs). previous_actions is a list (shown as repr)."""
    return f"""Analyze the following details to determine the next action:
    Confirmed Task: {confirmed_task}

    Previous Actions: {previous_actions}

    Last Action Detail: {last_job_gpt}

    
    Cleaned HTML: {cleaned_html}

    
Follow the guidelines provided in the system prompt. Return only the JSON response in the specified format."""


def build_messages(data_point):
    """The [system, user] messages for one step, from predict()'s data_point."""
    return [
        {"role": "system", "content": generate_prompt_system2()},
        {"role": "user", "content": generate_prompt_user2(
            data_point["confirmed_task"],
            data_point["gpt_actions"],
            data_point["last_action_gpt"],
            clean_text(data_point["cleaned_html"])
        )}
    ]


def remote_predict2(data_point, client, dump):
    """Ask the model; return (element, action, value, merged_action, summary), or None when the
    reply holds no {...}. A reply that cannot be parsed is asked again with the same messages
    (the client stops a run after 3 identical requests)."""
    messages = build_messages(data_point)
    with open(dump("messages.json"), "w", encoding='utf-8') as f:
        json.dump(messages, f, indent=4)
    while True:
        try:
            response_content = client.complete(messages)
            json_match = re.search(r"\{.*\}", response_content, re.DOTALL)
            if json_match:
                response_data = json.loads(json_match.group(0))
                return (
                    response_data["element"],
                    response_data["action"],
                    response_data["value"],
                    response_data["merged_action"],
                    response_data["summary"]
                )
            print("No valid JSON found in the response.")
            return None
        except Exception as e:
            print(f"Error during API call: {e}")


# JS pass: stamp data-seeact-id on every element (shadow roots included) and measure its box.
_STAMP_JS = '''() => {
    function getAllElements(root) {
        const elements = [];
        const treeWalker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT, null, false);
        let currentNode = treeWalker.nextNode();
        while (currentNode) {
            elements.push(currentNode);
            if (currentNode.shadowRoot) {
                elements.push(...getAllElements(currentNode.shadowRoot));
            }
            currentNode = treeWalker.nextNode();
        }
        return elements;
    }

    const allElements = getAllElements(document);
    return allElements.map((el, idx) => {
        const rect = el.getBoundingClientRect();
        let sid = String(idx + 1);
        try { el.setAttribute('data-seeact-id', sid); } catch (e) { sid = null; }
        return {
            tag: el.tagName.toLowerCase(),
            seeact_id: sid,
            boundingBox: {
                x: rect.x || 0,
                y: rect.y || 0,
                width: rect.width || 0,
                height: rect.height || 0
            }
        };
    });
}'''


class SeeActAgent:
    no_element_op = ["PRESS ENTER", "SCROLL UP", "SCROLL DOWN", "NEW TAB", "CLOSE TAB", "GO BACK", "GOTO",
                     "PRESS HOME", "PRESS END", "PRESS PAGEUP", "PRESS PAGEDOWN",
                     "GO FORWARD",
                     "TERMINATE", "NONE", "MEMORIZE", "SAY"]
    with_value_op = ["SELECT", "TYPE", "GOTO", "MEMORIZE", "SAY"]

    def __init__(self, task, website, save_file_dir, dump_dir, action_timeout_ms=8000,
                 viewport=None):
        self.task, self.website = task, website
        self.dump_dir, self.action_timeout_ms = dump_dir, action_timeout_ms
        self.viewport = viewport or {"width": 1280, "height": 720}
        self.session_control = {'active_page': None, 'context': None, 'browser': None}
        self.main_path = os.path.join(save_file_dir, datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.main_path, exist_ok=True)
        self.logger = self._setup_logger()
        self.taken_actions = []
        self.gpt_actions = []
        self.last_action_gpt = ""
        # observation counters, copied into run.json
        self.n_hidden_dropped = 0
        self.n_labels_added = 0
        self.n_drop_hidden_skipped = 0
        self.drop_hidden_state = "on"
        self.hidden_strict = "off"

    def _dump(self, name):
        os.makedirs(self.dump_dir, exist_ok=True)
        return os.path.join(self.dump_dir, name)

    def _setup_logger(self):
        """Log to agent.log in main_path and to the console."""
        logger = logging.getLogger('SeeActAgent')
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            f_handler = logging.FileHandler(os.path.join(self.main_path, 'agent.log'))
            f_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            c_handler = logging.StreamHandler()
            c_handler.setFormatter(logging.Formatter('%(message)s'))
            logger.addHandler(f_handler)
            logger.addHandler(c_handler)
        return logger

    # -- browser session -------------------------------------------------------------------
    async def page_on_close_handler(self):
        if self.session_control['context']:
            try:
                await self.session_control['active_page'].title()
            except Exception:
                self.logger.info("The active tab was closed. Will switch to the last page "
                                 "(or open a new default google page)")
                if self.session_control['context'].pages:
                    self.session_control['active_page'] = self.session_control['context'].pages[-1]
                    await self.session_control['active_page'].bring_to_front()
                else:
                    self.session_control['active_page'] = await self.session_control['context'].new_page()
                    try:
                        await self.session_control['active_page'].goto("https://www.google.com/", wait_until="load")
                    except Exception as e:
                        self.logger.info(f"Failed to navigate to Google: {e}")
                self.logger.info(f"Switched the active tab to: {self.session_control['active_page'].url}")

    async def page_on_navigation_handler(self, frame):
        self.session_control['active_page'] = frame.page

    async def page_on_crash_handler(self, page):
        self.logger.info(f"Page crashed: {page.url}")
        self.logger.info("Try to reload")
        await page.reload()

    async def page_on_open_handler(self, page):
        page.on("framenavigated", self.page_on_navigation_handler)
        page.on("close", self.page_on_close_handler)
        page.on("crash", self.page_on_crash_handler)
        self.session_control['active_page'] = page

    async def start(self, headless=False):
        self.playwright = await async_playwright().start()
        self.session_control['browser'] = await launch(self.playwright, headless=headless, args=[])
        self.session_control['context'] = await new_context(self.session_control['browser'], self.viewport)
        self.session_control['context'].on("page", self.page_on_open_handler)
        await self.session_control['context'].new_page()
        try:
            await self.session_control['active_page'].goto(self.website, wait_until="load")
            self.logger.info(f"Loaded website: {self.website}")
        except Exception as e:
            self.logger.info("Failed to fully load the webpage before timeout")
            self.logger.info(e)

    async def stop(self):
        try:
            close_context = self.session_control['context']
            self.session_control['context'] = None
            await close_context.close()
            self.logger.info("Browser context closed.")
        except Exception as e:
            self.logger.info(e)
        final_json = {"task": [self.task], "website": self.website,
                      "num_step": len(self.taken_actions), "action_history": self.taken_actions}
        with open(os.path.join(self.main_path, 'result.json'), 'w', encoding='utf-8') as file:
            json.dump(final_json, file, indent=4)
        self.logger.info("Agent stopped.")

    # -- one step ----------------------------------------------------------------------------
    async def observe(self):
        """Read the page and build predict()'s data_point and the element map."""
        try:
            await self.session_control["active_page"].wait_for_load_state('load')
        except Exception:
            pass
        page = self.session_control['active_page']
        html = await page.content()
        soup_find_all = BeautifulSoup(html, 'html.parser').find_all()

        # 1. stamp an id on every live element (and measure it); re-read the HTML with the stamps
        # (up to 5 tries: BeautifulSoup also counts tags inside <template>, which the walk skips)
        elements_data = []
        for _ in range(5):
            elements_data = await page.evaluate(_STAMP_JS)
            if len(elements_data) >= len(soup_find_all) / 2:
                break
        html = await page.content()
        soup = BeautifulSoup(html, 'html.parser')
        soup_find_all = soup.find_all()
        return self._build_observation(page, soup, soup_find_all, elements_data)

    def _build_observation(self, page, soup, soup_find_all, elements_data):
        # element_map: tag+ordinal -> box (used only by the hidden-element filter below);
        # id_map: stamped id -> box; locator_map: id the model sees -> Playwright locator.
        element_map, id_map, locator_map, tag_count = {}, {}, {}, {}
        for i, el in enumerate(elements_data, start=1):
            element_tag = el['tag']
            tag_count[element_tag] = tag_count[element_tag] + 1 if element_tag in tag_count else 0
            element_map[f"{element_tag}_{tag_count[element_tag]}"] = {
                'backend_node_id': str(i), 'boundingBox': el['boundingBox']}
            sid = el.get('seeact_id')
            if sid is not None:
                locator = page.locator(f'[data-seeact-id="{sid}"]')
                id_map[sid] = {'backend_node_id': sid, 'boundingBox': el['boundingBox']}
            else:
                locator = page.locator(element_tag).nth(tag_count[element_tag])
            locator_map[str(i)] = {'selector': locator, 'tag': element_tag, 'description': ''}

        # 2. write backend_node_id and bounding_box_rect onto every stamped tag
        for tag in soup_find_all:
            sid = tag.get('data-seeact-id')
            data = id_map.get(sid) if sid is not None else None
            if data is not None:
                tag['backend_node_id'] = data['backend_node_id']
                bb = data['boundingBox']
                tag['bounding_box_rect'] = f"{bb['x']},{bb['y']},{bb['width']},{bb['height']}"

        # 3. drop elements the page does not render (0x0 box) unless a descendant is rendered
        n_hidden_dropped = 0
        rendered, measured, tag_count3 = {}, {}, {}
        for tag in soup.find_all():
            tag_count3[tag.name] = tag_count3[tag.name] + 1 if tag.name in tag_count3 else 0
            data = element_map.get(f"{tag.name}_{tag_count3[tag.name]}")
            if data is None:
                continue
            bb = data["boundingBox"]
            measured[id(tag)] = True
            rendered[id(tag)] = (bb["width"] >= 1 and bb["height"] >= 1)

        def _has_rendered_descendant(t):
            return any(rendered.get(id(d)) for d in t.find_all(True, recursive=True))

        for tag in soup.find_all():
            if getattr(tag, "decomposed", False) or tag.parent is None:
                continue
            if tag.name in ("html", "body"):
                continue
            if not measured.get(id(tag)) or rendered.get(id(tag)):
                continue
            if _has_rendered_descendant(tag):
                continue
            n_hidden_dropped += 1 + len(tag.find_all(True, recursive=True))
            tag.decompose()
        self.n_hidden_dropped += n_hidden_dropped

        # 4. controls named only by aria-label/title/placeholder get that name as text
        n_labels_added = 0
        for tag in soup.find_all():
            if getattr(tag, "decomposed", False) or tag.parent is None:
                continue
            name = tag.get("aria-label") or tag.get("title") or tag.get("placeholder")
            if not name or not str(name).strip():
                continue
            if tag.get_text(strip=True):
                continue
            label = str(name).strip()[:120]
            if tag.find(True) is None:
                tag.string = label
            else:
                tag.append(NavigableString(" " + label))
            n_labels_added += 1
        self.n_labels_added += n_labels_added

        for script in soup(["script", "head", "style", "link"]):
            script.decompose()
        clean_html = str(soup)

        # 5. SeeAct/Mind2Web pruning
        cleaned_html, _ = get_candidates_from_html(clean_html)
        with open(self._dump("cleaned_html.html"), "w", encoding='utf-8') as f:
            print(cleaned_html, file=f)

        data_point = {"confirmed_task": self.task, "gpt_actions": self.gpt_actions,
                      "last_action_gpt": self.last_action_gpt, "cleaned_html": cleaned_html}
        return data_point, locator_map

    async def predict(self, client):
        """One model call. Returns {element, action, value, summary, last_action_gpt} or None."""
        data_point, locator_map = await self.observe()
        result = remote_predict2(data_point, client, self._dump)
        with open(self._dump("result_ret.json"), "w", encoding='utf-8') as f:
            print(result, file=f)
        if result is None:
            return None
        key = result[0]
        if key in locator_map:
            element = locator_map[key]
        else:       # GO BACK / TERMINATE etc. name no element; a bad id must not end the run
            if str(result[1]).upper() not in ("GO BACK", "GO FORWARD", "TERMINATE",
                                              "PRESS ENTER", "SCROLL UP", "SCROLL DOWN"):
                self.logger.info(f"element id {key!r} not in locator_map for action "
                                 f"{result[1]!r}; proceeding without an element")
            element = {"selector": None, "tag": "", "description": ""}
        return {"element": element, "action": result[1], "value": result[2],
                "summary": result[3], "last_action_gpt": result[4]}

    async def perform_action(self, target_element=None, action_name=None, value=None, element_repr=""):
        if target_element is not None:
            selector = target_element['selector']
            element_repr = target_element['description']
        else:
            selector = None
        page = self.session_control['active_page']
        t = self.action_timeout_ms

        if action_name == "CLICK" and selector:
            # an overlay that eats the click: press Escape once and try again (never force-click)
            try:
                await selector.click(timeout=t)
            except Exception as e:
                if "intercepts pointer events" not in str(e):
                    raise
                self.logger.info("click intercepted by an overlay; pressing Escape and retrying")
                try:
                    await page.keyboard.press("Escape")
                    await page.wait_for_timeout(400)
                except Exception:
                    pass
                await selector.click(timeout=t)
            self.logger.info(f"Clicked on element: {element_repr}")
        elif action_name == "HOVER" and selector:
            await selector.hover(timeout=t)
            self.logger.info(f"Hovered over element: {element_repr}")
        elif action_name == "TYPE" and selector:
            await selector.fill(value)
            await selector.fill(value)
            self.logger.info(f"Typed '{value}' into element: {element_repr}".encode('utf-8'))
        elif action_name == "SCROLL UP":
            await page.evaluate(f"window.scrollBy(0, -{self.viewport['height'] // 2});")
            self.logger.info("Scrolled up")
        elif action_name == "SCROLL DOWN":
            await page.evaluate(f"window.scrollBy(0, {self.viewport['height'] // 2});")
            self.logger.info("Scrolled down")
        elif action_name in ("PRESS HOME", "PRESS END", "PRESS PAGEUP", "PRESS PAGEDOWN"):
            key = {"PRESS HOME": "Home", "PRESS END": "End", "PRESS PAGEUP": "PageUp",
                   "PRESS PAGEDOWN": "PageDown"}[action_name]
            await page.keyboard.press(key)
            self.logger.info(f"Pressed {key} key")
        elif action_name == "NEW TAB":
            await self.session_control['context'].new_page()
            self.logger.info("Opened a new tab")
        elif action_name == "CLOSE TAB":
            await page.close()
            self.logger.info("Closed the current tab")
        elif action_name == "GO BACK":
            await page.go_back()
            self.logger.info("Navigated back")
        elif action_name == "GO FORWARD":
            await page.go_forward()
            self.logger.info("Navigated forward")
        elif action_name == "GOTO" and value:
            await page.goto(value, wait_until="load")
            self.logger.info(f"Navigated to {value}")
        elif action_name == "PRESS ENTER" and selector:
            await selector.press('Enter')
            self.logger.info(f"Pressed Enter on element: {element_repr}")
        elif action_name == "PRESS ENTER":
            await page.keyboard.press('Enter')
            self.logger.info(f"Pressed Enter on element: {element_repr}")
        elif action_name == "SELECT" and selector:
            await select_option(selector, value)
            self.logger.info(f"Selected option '{value}' from element: {element_repr}".encode('utf-8'))
        elif action_name == "TERMINATE":
            self.logger.info("Task has been marked as complete. Terminating...")
        elif action_name == "NONE":
            self.logger.info("No action necessary at this stage. Skipped")
        elif action_name == "SAY":
            self.logger.info(f"Say {value} to the user")
        elif action_name == "MEMORIZE":
            self.logger.info(f"Keep {value} to the action history.")
        else:
            raise Exception(f"Unsupported or improperly specified action: {action_name}")
        if action_name in self.no_element_op and target_element is None:
            new_action = action_name
        else:
            new_action = "[" + target_element['tag'] + "]" + " "
            new_action += target_element['description'] + " -> " + action_name
        if action_name in self.with_value_op:
            new_action += ": " + value
        await sleep(2)
        return new_action

    async def execute(self, prediction_dict):
        """Do the predicted action. Returns 0, or 1 if the browser could not do it (the failure
        text then goes into the history the model sees next step)."""
        pred_element = prediction_dict["element"]
        pred_action = prediction_dict["action"]
        pred_value = prediction_dict["value"]
        pred_gpt_summary = prediction_dict["summary"]
        pred_last_action_gpt = prediction_dict["last_action_gpt"]
        try:
            new_action = await self.perform_action(pred_element, pred_action, pred_value)
            self.taken_actions.append(new_action)
            self.gpt_actions.append(pred_gpt_summary)
            self.last_action_gpt = pred_last_action_gpt
            return 0
        except Exception as e:
            new_action = f"Failed to perform {pred_action} on {pred_element['description']} with value '{pred_value}': {e}"
            gpt_new_action = f"Failed to perform {pred_gpt_summary} : {e}"
            self.logger.info(new_action)
            self.taken_actions.append(new_action)
            self.gpt_actions.append(gpt_new_action)
            self.last_action_gpt = gpt_new_action
            return 1
