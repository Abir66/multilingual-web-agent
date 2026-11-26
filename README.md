# multilingual-web-agent

- [`mind2web-experiment/`](mind2web-experiment/): offline, step-level test on Mind2Web pages in
  7 languages (100 tasks, 790 steps); a text-only model picks one element and action per step.
- [`live-sites-experiment/`](live-sites-experiment/): a text-only agent doing whole tasks on 9 real
  websites in the same 7 languages (35 task families x 7 = 245 tasks), with a grader and page checks.
- [`xwebagentbench-shop-experiment/`](xwebagentbench-shop-experiment/): an agent shopping on the
  X-WebAgentBench site in 5 languages (47 matched requests); trimmed upstream code with our changes.
- [`translation-pipeline/`](translation-pipeline/): the tool that translated the Mind2Web pages,
  task sentences and typed values from English into the 6 other languages (Gemini by default).
