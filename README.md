# Multilingual Web Agents

How well do web agents perform in languages other than English? This repository holds
the code behind our work on that question. We give agents the same tasks in up to seven
languages (English, Bengali, Hindi, Spanish, Portuguese, Chinese and Russian) and compare how
well they do in each one.

## Overview

The study uses four testbeds, and each one lives in its own folder with its own README:

| Folder                                              | What it does                                                                                                                                                                                                                                            |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`multilingual-mind2web/`](multilingual-mind2web/) | An test on saved Mind2Web pages translated into all seven languages (100 tasks, 790 steps). At each step the model picks one element on the page and the action to take, and each step is scored on its own. Task and page languages can also be mixed. |
| [`live-website/`](live-website/)                   | An agent doing whole tasks on nine real websites, such as YouTube, Wikipedia and Google Flights: 35 tasks in all seven languages. A model grades each run from screenshots.                                                                             |
| [`x-webagentbench-exp/`](x-webagentbench-exp/)     | An agent shopping in the X-WebAgentBench online shop, on 47 shopping requests that exist in English, Hindi, Chinese, Russian and Spanish.                                                                                                               |


[`translation/`](translation/) contains our translation pipeline for translating the Mind2Web pages.


All the code can call any model on [OpenRouter](https://openrouter.ai), or Gemini on Google
Vertex AI. The Mind2Web and live-website code also works with any OpenAI-compatible API.

## Setup

```bash
git clone https://github.com/Abir66/multilingual-web-agent.git
cd multilingual-web-agent/multilingual-mind2web    # or live-website, x-webagentbench-exp, translation
pip install -r requirements.txt
cp .env.example .env                               # then add your API keys
```

Each folder is independent, with its own requirements and its own `.env`. The folder READMEs
explain the keys they need, how to run one example, and how to reproduce the paper's runs and
scores.

## Data and run logs

Both are on Hugging Face. The translated Mind2Web dataset is [Abir66/multilingual-mind2web](https://huggingface.co/datasets/Abir66/multilingual-mind2web), and the run logs
of every model in the paper are in [Abir66/multilingual-web-agent-runs](https://huggingface.co/datasets/Abir66/multilingual-web-agent-runs), one folder per experiment. The translated pages come
from Mind2Web's test split, so we share them as a password-protected, gated download, as
Mind2Web asks.

## Acknowledgements

The tasks and saved pages come from [Mind2Web](https://github.com/OSU-NLP-Group/Mind2Web)
(Deng et al., 2023). The live-website agent is based on
[SeeAct](https://github.com/OSU-NLP-Group/SeeAct) (licence in `live-website/web/LICENSE-SeeAct`).
The shop, its data and its scoring come from
[X-WebAgentBench](https://github.com/WPENGxs/X-WebAgentBench) (ACL 2025 Findings, MIT licence in
`x-webagentbench-exp/LICENSE`).
