# Multilingual web agents

Do AI web agents do worse when the task and the website are not in English? This repository holds
the code we used to find out. We test the same tasks in up to 7 languages: English (en), Bengali (bn),
Hindi (hi), Spanish (es), Portuguese (pt), Chinese (zh) and Russian (ru).

## What is in here

| Folder | What it is | Languages |
|---|---|---|
| [`multilingual-mind2web/`](multilingual-mind2web/) | Saved web pages from Mind2Web (100 tasks, 790 steps). At each step the model picks one button, box or link and says what to do with it. Each step is scored. You can also mix languages, e.g. a Hindi task on an English page. | all 7 |
| [`live-website/`](live-website/) | An agent doing whole tasks on 9 real websites (YouTube, Wikipedia, Google Flights, ...). 35 tasks × 7 languages = 245 tasks. A model judges each run from screenshots, and simple page checks back it up. | all 7 |
| [`x-webagentbench-exp/`](x-webagentbench-exp/) | An agent shopping on the X-WebAgentBench test shop: 47 shopping requests that exist in all 5 of its languages. Upstream code, trimmed, with our fixes marked. | en hi zh ru es |
| [`translation/`](translation/) | The tool that translated the Mind2Web pages, task sentences and typed text from English into the other 6 languages. | en → 6 |

Each folder has its own README with setup, one example run, how to reproduce the paper runs and how to score them.
The code works with any model on [OpenRouter](https://openrouter.ai) or with Gemini on Google Vertex AI.

## Data and run logs

The large files are on Hugging Face, not in this repository:
- the translated Mind2Web dataset (password zip, gated, because Mind2Web asks that its test data is not posted in plain text);
- the run logs of every model in the paper, one repository per experiment (Mind2Web, live websites, shop).

The links will be added here when the repositories are public.

## What we found (short)

- **Saved Mind2Web pages:** almost every model is a little worse outside English, usually by 0 to 3 points of 100.
  Bengali and Hindi lose the most. Models still find the right button; much of the loss is on typing steps, where they type the English word.
- **Shop:** under the benchmark's own rules, Hindi is the only clear loss, for 3 of 4 models. Most of it comes from searching in English letters in an all-Hindi shop.
- **Live websites:** no clear language gap (35 tasks per language). The website matters much more than the language.

## Quick start

```bash
git clone https://github.com/Abir66/multilingual-web-agent.git
cd multilingual-web-agent/multilingual-mind2web     # or live-website, x-webagentbench-exp, translation
cat README.md
```

API keys go in a `.env` file in each folder (copy `.env.example`). Never commit it.

## Credits

- Mind2Web (Deng et al., 2023): tasks and saved pages.
- SeeAct: the live-website agent is based on it (licence in `live-website/web/LICENSE-SeeAct`).
- X-WebAgentBench (ACL 2025 Findings): the shop, its data and its scoring (MIT licence in `x-webagentbench-exp/LICENSE`).

## Citation

Coming with the paper.
