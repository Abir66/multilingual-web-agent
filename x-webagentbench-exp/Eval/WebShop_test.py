from WebShopEnv import webshopEnv
from WebShop_prompt import *
from multilingual_text import *
import json
import re
from tqdm import tqdm
import time
import xwab_gen  # ours: model callers + step cap + money guard (see xwab_gen.py)


class WebShop_test():

    def __init__(self, model, saved_log_path):
        self.env = webshopEnv()
        self.model = model
        self.saved_log_path = f'{saved_log_path}'

    def get_clickable_actions(self, observation, language):
        available_actions = {}
        pattern = r'\[(.*?)\]'
        match = re.findall(pattern, observation)
        if webshop_search[language] in match:
            available_actions["has_search_bar"] = True
        else:
            available_actions["has_search_bar"] = False

        available_actions["clickables"] = str(match)
        output = f'Observation:\n{observation}\n\nAvailable Actions:\n' + str(available_actions)
        return output


    def get_action(self, action):
        try:
            if '<think>' in action:
                action = action.split('</think>')[-1]
            action = action.split('Action: ')[1]
        except:
            action = 'Not find \"Action: \", can\'t split.'
        return action

    def search_find_buy_item(self, i, observation, history=[], language='en', need_re_search=False, loop=False, re_search_times=0, limit_re_search_times=3):
        if need_re_search:
            if re_search_times > limit_re_search_times:
                history.append({"role": "user", "content": f'limit re search times'})
                reward = 0
                return reward, history
            try:
                re_search_times += 1
                ########## re search: prompt -> llm ##########
                search_action, history = self.model(observation, history=history, language=language)
                search_action = self.get_action(search_action)
                if search_action == 'Not find \"Action: \", can\'t split.':
                    raise Exception
                ########## re search -> webshop ##########
                res = self.env.step(f'{language}/fixed_{i}', search_action, 'search')
                observation = res[0]
                observation = self.get_clickable_actions(observation, language)
                # print(f'Action: {search_action}\nObservation: {observation}\n')
            except:
                history.append({"role": "user", "content": f'action error: {search_action}'})
                if loop:
                    reward, history = self.search_find_buy_item(i, observation, history=history, language=language, need_re_search=False, loop=True, re_search_times=re_search_times)
                else:
                    reward = 0
                return reward, history

        ########## find: prompt -> llm ##########
        action, history = self.model(observation, history=history, language=language)
        action = self.get_action(action)

        ########## Error handling ##########
        if language != 'ur' or 'ar':
            if action.startswith('['):
                pattern = r'\[(.*?)\]'
                match = re.search(pattern, action)
                if match:
                    action = match.group(1)
        ########## judgment statement ##########
        if action.lower().startswith(f'{env_click[language]}[') or action.lower().endswith(f']{env_click[language]}'):
            action_attr = 'click'
            pattern = r'\[(.*?)\]'
            match = re.search(pattern, action)
            if match:
                button = match.group(1)
            else:
                button = action
            try:
                ##### still find -> webshop #####
                if button == webshop_prev[language] or button == webshop_next[language] or button == f'< {webshop_prev[language]}' or button == f'{webshop_next[language]} >':
                    action = action.replace('< ', '')
                    action = action.replace(' >', '')
                    res = self.env.step(f'{language}/fixed_{i}', action, action_attr)
                    observation = res[0]
                    observation = self.get_clickable_actions(observation, language)
                    # print(f'Action: {action}\nObservation: {observation}\n')
                    reward, history = self.search_find_buy_item(i, observation, history=history, language=language, need_re_search=False, re_search_times=re_search_times)
                ##### re search -> webshop #####
                elif button == webshop_back_btu[language]:
                    res = self.env.step(f'{language}/fixed_{i}', action, action_attr)
                    observation = res[0]
                    observation = self.get_clickable_actions(observation, language)
                    # print(f'Action: {action}\nObservation: {observation}\n')
                    reward, history = self.search_find_buy_item(i, observation, history=history, language=language, need_re_search=True, re_search_times=re_search_times+1)
                ##### click buy btu -> webshop #####
                elif button == webshop_buy[language]:
                    res = self.env.step(f'{language}/fixed_{i}', action, action_attr)
                    observation = res[0]
                    observation = self.get_clickable_actions(observation, language)
                    # print(f'Action: {action}\nObservation: {observation}\n')
                    reward = res[1]
                    history.append({"role": "user", "content": observation})
                    return reward, history
                ##### click item/attr -> webshop #####
                else:
                    res = self.env.step(f'{language}/fixed_{i}', action, action_attr)
                    observation = res[0]
                    observation = self.get_clickable_actions(observation, language)
                    # print(f'Action: {action}\nObservation: {observation}\n')
                    reward, history = self.search_find_buy_item(i, observation, history=history, language=language, need_re_search=False, re_search_times=re_search_times)
            except:
                # print(f'click item/attr/other error: {action}')
                history.append({"role": "user", "content": f'click item/attr/other error: {action}'})
                if loop:
                    reward, history = self.search_find_buy_item(i, observation, history=history, language=language, need_re_search=False, loop=True, re_search_times=re_search_times)
                else:
                    reward = 0
            return reward, history
        else:
            # print(f'action error: {action}')
            history.append({"role": "user", "content": f'action error: {action}'})
            if loop:
                reward, history = self.search_find_buy_item(i, observation, history=history, language=language, need_re_search=False, loop=True, re_search_times=re_search_times)
            else:
                reward = 0
            return reward, history

    # ours: resume (resumed runs). Re-plays the logged replies of episodes that the benchmark rules ended early, then lets the model go on under the relaxed rules.
    def test_direct_resume(self, language, n=50):
        # Input XWAB_RESUME_FILE: jsonl of old episodes (task, lang, history). For each: reset the same session, feed the LOGGED replies in
        # order (no model call) and check that every page text the env gives equals the logged page text (else end='replay_mismatch',
        # not continued). The breaking action then gets the relaxed handling; from there the model is called live (same history prefix)
        # until it buys or hits the 40-call cap (replayed calls count). Rules after the break = test_direct_lenient (shop7), plus an intended restore of the env
        # state after a failed step. KNOWN LIMIT (as in the paper runs): with XWAB_TAG set the env stores state under a tagged key, but the snapshot uses the untagged key, so it is None and nothing is restored. Crash-safe: every live call is in XWAB_STEP_LOG;
        # an unfinished episode is resumed by replaying its logged live steps too (with the same page check).
        import os, copy
        ep_path = os.environ['XWAB_EPISODES']; step_log = os.environ['XWAB_STEP_LOG']
        fixed_log = os.environ.get('XWAB_SITE_FIXED_LOG', 'fixed_log.jsonl')
        NOTE = os.environ.get('XWAB_INVALID_NOTE', 'Invalid action! Nothing was performed. The page is unchanged.')
        src = [json.loads(l) for l in open(os.environ['XWAB_RESUME_FILE'], encoding='utf-8')]
        src = [e for e in src if e['lang'] == language]
        if os.environ.get('XWAB_TASK_IDS'):
            keep = json.loads(os.environ['XWAB_TASK_IDS']); src = [e for e in src if e['task'] in keep]
        done = set()
        if os.path.exists(ep_path):
            for l in open(ep_path, encoding='utf-8'):
                try:
                    e_ = json.loads(l)
                    if e_.get('end') != 'api_fail': done.add(e_['task'])   # ours: an API failure is not finished; a re-run retries it
                except Exception: pass

        class Mismatch(Exception): pass

        def _step_log(rec):
            with open(step_log, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())

        for old in src:
            i = old['task']
            if i in done: continue
            H = old['history']; K = old['old_n_calls']
            obs_q = [H[1 + 2 * k]['content'] for k in range(K)]; rep_q = [H[2 + 2 * k]['content'] for k in range(K)]
            # live steps already logged by an earlier, interrupted attempt of this episode -> replayed too (crash-safe resume)
            prev = {}
            if os.path.exists(step_log):
                for l in open(step_log, encoding='utf-8'):
                    try: r = json.loads(l)
                    except Exception: continue
                    if r.get('event') == 'step' and r.get('task') == i and r.get('lang') == language and r.get('response') not in (None, 'API_FAILURE'):
                        prev[r['step']] = r
            s_ = K + 1
            while s_ in prev:
                obs_q.append(prev[s_]['observation']); rep_q.append(prev[s_]['response']); s_ += 1
            n_prev_live = len(rep_q) - K
            st = {'k': 0}

            def model(text, history):
                k = sum(1 for m in history[1:] if m['role'] == 'system')
                if k < len(rep_q):
                    if text != obs_q[k]:
                        raise Mismatch(json.dumps({'step': k + 1, 'logged': obs_q[k][:400], 'env': text[:400]}, ensure_ascii=False))
                    if not history:
                        base = get_base_prompt(language)
                        if base != H[0]['content']: raise Mismatch('system prompt differs')
                        history = [{'role': 'system', 'content': base}, {'role': 'user', 'content': text}]
                    else:
                        history.append({'role': 'user', 'content': text})
                    history.append({'role': 'system', 'content': rep_q[k]})
                    _step_log({'event': 'replay' if k < K else 'replay_live', 'task': i, 'lang': language, 'step': k + 1, 't': time.time()})
                    return rep_q[k], history
                return self.model(text, history=history, language=language)

            xwab_gen.set_task(i, language)
            history = []; reward = 0; reward_fixed = None; err = None; t0 = time.time(); invalid = []; back_n = 0; end = None
            mismatch = None; break_as = None; fixed_rec = None
            sess = f'{language}/fixed_{i}'
            fl_off = os.path.getsize(fixed_log) if os.path.exists(fixed_log) else 0
            try:
                res = self.env.step(sess, '', 'reset')
                observation = self.get_clickable_actions(res[0], language)
                on_search_page = True
                prefix = ''
                while True:
                    raw, history = model(prefix + observation, history)
                    if raw in ('CAPPED', 'API_FAILURE'):
                        end = 'capped' if raw == 'CAPPED' else 'api_fail'; break
                    action = self.get_action(raw)
                    step_no = sum(1 for m in history[1:] if m['role'] == 'system')
                    if action.startswith('['):
                        m_ = re.search(r'\[(.*?)\]', action)
                        if m_: action = m_.group(1)
                    low = action.lower()
                    ok = False; kind = 'invalid'
                    snap = copy.deepcopy(self.env.sessions.get(sess))
                    if on_search_page and low.startswith(env_search[language] + '['):
                        try:
                            res = self.env.step(sess, action, 'search'); ok = True; kind = 'search'
                            on_search_page = False
                        except Exception: pass
                    elif (not on_search_page) and (low.startswith(env_click[language] + '[') or low.endswith(']' + env_click[language])):
                        m_ = re.search(r'\[(.*?)\]', action); button = m_.group(1) if m_ else action
                        try:
                            if button == f'< {webshop_prev[language]}' or button == f'{webshop_next[language]} >':
                                action = action.replace('< ', '').replace(' >', '')
                            res = self.env.step(sess, action, 'click'); ok = True; kind = 'click'
                            if button == webshop_back_btu[language]:
                                on_search_page = True; back_n += 1; kind = 'back'
                            elif button == webshop_buy[language]:
                                reward = res[1]; observation = self.get_clickable_actions(res[0], language)
                                history.append({"role": "user", "content": observation}); end = 'bought'
                                if step_no == K: break_as = 'buy'
                                break
                        except Exception: pass
                    if not ok:
                        if snap is not None: self.env.sessions[sess] = snap   # failed step: put the env state back (no effect when XWAB_TAG is set, see the known limit above)
                    if step_no == K: break_as = kind
                    if ok:
                        observation = self.get_clickable_actions(res[0], language); prefix = ''
                    else:
                        invalid.append({'step': step_no, 'action': action[:200], 'on_search_page': on_search_page})
                        prefix = NOTE + '\n'
            except Mismatch as e:
                mismatch = str(e)[:900]; end = 'replay_mismatch'; reward = None
            except Exception as e:
                err = repr(e)[:300]; reward = 0; end = 'exception'
            if end == 'bought' and os.path.exists(fixed_log):
                time.sleep(0.5)
                with open(fixed_log, encoding='utf-8') as f:
                    f.seek(fl_off); new = f.read()
                for l in new.splitlines():
                    try: x = json.loads(l)
                    except Exception: continue
                    if x.get('language') == language and str(x.get('session', '')).split('/')[-1] in (f'fixed_{i}', f"fixed_{os.environ.get('XWAB_TAG', '')}_{i}"):   # site session = fixed_<XWAB_TAG>_<task>
                        fixed_rec = x
                if fixed_rec is not None:
                    reward_fixed = fixed_rec.get('reward_fixed')
            replies = [m['content'] for m in history[1:] if m['role'] == 'system']
            rec = {'task': i, 'lang': language, 'model': old.get('model'), 'old_end': old['old_end'], 'old_reward': old['old_reward'],
                   'old_n_calls': K, 'n_replayed_old': K, 'n_replayed_live': n_prev_live, 'break_handled_as': break_as,
                   'reward': reward, 'reward_fixed': reward_fixed, 'fixed_log_reward': (fixed_rec or {}).get('reward'),
                   'end': end, 'n_calls': len(replies), 'n_live_calls': max(0, len(replies) - K), 'error': err, 'mismatch': mismatch,
                   'n_invalid': len(invalid), 'invalid': invalid, 'n_back': back_n, 'lenient': True, 'resumed': True,
                   'secs': round(time.time() - t0, 1), 'history': history}
            with open(ep_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())
        return 0.0

    # ours: relaxed rules (conditions c, d). An invalid action gets a note and the same page; the episode goes on (as in the original WebShop).
    def test_direct_lenient(self, language, n=50):
        import os
        log_path = f'{self.saved_log_path}_{language}.json'
        ep_path = os.environ.get('XWAB_EPISODES', f'{self.saved_log_path}_{language}_episodes.jsonl')
        ids = json.loads(os.environ['XWAB_TASK_IDS']) if os.environ.get('XWAB_TASK_IDS') else list(range(n))
        NOTE = os.environ.get('XWAB_INVALID_NOTE', 'Invalid action! Nothing was performed. The page is unchanged.')
        logs = {}
        if os.path.exists(ep_path):
            for l in open(ep_path):
                try:
                    e = json.loads(l)
                    if e.get('end') != 'api_fail': logs[e['task']] = e   # ours: an API failure is not finished; a re-run retries it
                except Exception: pass
        with tqdm(total=len(ids)) as pbar:
            for i in ids:
                if i in logs:
                    pbar.update(1); continue
                history = []; reward = 0; err = None; t0 = time.time(); invalid = []; back_n = 0; end = None
                xwab_gen.set_task(i, language)
                sess = f'{language}/fixed_{i}'
                try:
                    res = self.env.step(sess, '', 'reset')
                    observation = self.get_clickable_actions(res[0], language)
                    on_search_page = True
                    prefix = ''
                    while True:
                        raw, history = self.model(prefix + observation, history=history, language=language)
                        if raw in ('CAPPED', 'API_FAILURE'):
                            end = 'capped' if raw == 'CAPPED' else 'api_fail'; break
                        action = self.get_action(raw)
                        step_no = sum(1 for m in history[1:] if m['role'] == 'system')
                        if action.startswith('['):
                            m_ = re.search(r'\[(.*?)\]', action)
                            if m_: action = m_.group(1)
                        low = action.lower()
                        ok = False
                        if on_search_page and low.startswith(env_search[language] + '['):
                            try:
                                res = self.env.step(sess, action, 'search'); ok = True
                                on_search_page = False
                            except Exception: pass
                        elif (not on_search_page) and (low.startswith(env_click[language] + '[') or low.endswith(']' + env_click[language])):
                            m_ = re.search(r'\[(.*?)\]', action); button = m_.group(1) if m_ else action
                            try:
                                if button == f'< {webshop_prev[language]}' or button == f'{webshop_next[language]} >':
                                    action = action.replace('< ', '').replace(' >', '')
                                res = self.env.step(sess, action, 'click'); ok = True
                                if button == webshop_back_btu[language]:
                                    on_search_page = True; back_n += 1
                                elif button == webshop_buy[language]:
                                    reward = res[1]; observation = self.get_clickable_actions(res[0], language)
                                    history.append({"role": "user", "content": observation}); end = 'bought'; break
                            except Exception: pass
                        if ok:
                            observation = self.get_clickable_actions(res[0], language); prefix = ''
                        else:
                            invalid.append({'step': step_no, 'action': action[:200], 'on_search_page': on_search_page})
                            prefix = NOTE + '\n'
                except Exception as e:
                    err = repr(e)[:300]; reward = 0; end = 'exception'
                replies = [m['content'] for m in history[1:] if m['role'] == 'system']
                rec = {'task': i, 'lang': language, 'reward': reward, 'end': end, 'n_calls': len(replies), 'error': err,
                       'n_invalid': len(invalid), 'invalid': invalid, 'n_back': back_n, 'lenient': True,
                       'secs': round(time.time() - t0, 1), 'history': history}
                with open(ep_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())
                logs[i] = rec
                pbar.update(1)
        json.dump({str(k): {'history': v['history'], 'reward': v['reward']} for k, v in logs.items()}, open(log_path, 'w', encoding='utf-8'), ensure_ascii=False)
        return sum(v['reward'] for v in logs.values()) / max(1, len(ids))

    # ours: rewritten. History reset: a fresh history for every episode (upstream reused the old one after an error), one line saved per episode (so a crashed run can continue),
    # task ids from XWAB_TASK_IDS, capped / api_fail marked as end reasons. Prompts and site calls are unchanged.
    def test_direct(self, language, n=50):
        import os
        if os.environ.get('XWAB_RESUME_FILE'): return self.test_direct_resume(language, n)  # ours: resumed runs
        if os.environ.get('XWAB_LENIENT') == '1': return self.test_direct_lenient(language, n)  # ours: relaxed rules
        log_path = f'{self.saved_log_path}_{language}.json'
        ep_path = os.environ.get('XWAB_EPISODES', f'{self.saved_log_path}_{language}_episodes.jsonl')
        ids = json.loads(os.environ['XWAB_TASK_IDS']) if os.environ.get('XWAB_TASK_IDS') else list(range(n))
        logs = {}
        if os.path.exists(ep_path):   # resume: skip finished episodes
            for l in open(ep_path):
                try:
                    e = json.loads(l)
                    if e.get('end') != 'api_fail': logs[e['task']] = e   # ours: an API failure is not finished; a re-run retries it
                except Exception: pass
        with tqdm(total=len(ids)) as pbar:
            for i in ids:
                if i in logs:
                    pbar.update(1); continue
                history = []; reward = 0; err = None; t0 = time.time()
                xwab_gen.set_task(i, language)
                try:
                    res = self.env.step(f'{language}/fixed_{i}', '', 'reset')
                    observation = self.get_clickable_actions(res[0], language)
                    search_action, history = self.model(observation, history=[], language=language)
                    search_action = self.get_action(search_action)
                    res = self.env.step(f'{language}/fixed_{i}', search_action, 'search')
                    observation = self.get_clickable_actions(res[0], language)
                    reward, history = self.search_find_buy_item(i, observation, history=history, language=language, need_re_search=False, loop=False)
                except Exception as e:
                    err = repr(e)[:300]; reward = 0
                replies = [m['content'] for m in history[1:] if m['role'] == 'system']
                last = history[-1]['content'] if history else ''
                if any(r == 'CAPPED' for r in replies): reason = 'capped'
                elif any(r == 'API_FAILURE' for r in replies): reason = 'api_fail'
                elif err: reason = 'exception'
                elif last.startswith('action error') : reason = 'invalid_action'
                elif last.startswith('click item/attr/other error'): reason = 'click_error'
                elif last.startswith('limit re search times'): reason = 'research_limit'
                elif history and history[-1]['role'] == 'user': reason = 'bought'
                else: reason = 'other'
                rec = {'task': i, 'lang': language, 'reward': reward, 'end': reason, 'n_calls': len(replies), 'error': err,
                       'secs': round(time.time() - t0, 1), 'history': history}
                with open(ep_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())
                logs[i] = rec
                pbar.update(1)
        json.dump({str(k): {'history': v['history'], 'reward': v['reward']} for k, v in logs.items()}, open(log_path, 'w', encoding='utf-8'), ensure_ascii=False)
        return sum(v['reward'] for v in logs.values()) / max(1, len(ids))
