# Demo script: BuddhiVivek: Crowd Simulation

Video: [DEMO_VIDEO.mp4](./DEMO_VIDEO.mp4) (54 s, Real Output)

| Time | On screen | Narration |
|---|---|---|
| 0:00-0:07 | Title card | How will people react to a piece of news? BuddhiVivek builds a crowd of simulated people and lets them discuss it. |
| 0:07-0:17 | Architecture diagram | An event is routed to a topic area. Personas are generated with different ages, jobs and moods. They interact in rounds, and a report sums up the result. |
| 0:17-0:28 | The full test suite | I ran every test on this computer, and all fifty nine passed. The language model is replaced by fixed answers, so the tests need no key and no internet. |
| 0:28-0:38 | The custom transformer, tiny version | The project also has its own transformer design. This is a tiny, untrained version, used only to prove that the code runs and gives output of the right shape. |
| 0:38-0:45 | How personas are defined | Each persona has traits such as age, job, mood and influence, and these shape how the agent reacts. |
| 0:45-0:54 | How to run and status | Full simulations need a language model key. The big transformer has not been trained, so no results are claimed for it. |

<!-- detailed-video:start -->
## Detailed video

Video: [DEMO_VIDEO_DETAILED.mp4](./DEMO_VIDEO_DETAILED.mp4) (3:14, 1080p)

| Time | On screen | Narration |
|---|---|---|
| 0:00 | A broken connection looks like boredom | When a model call fails here, the simulated person is saved as someone who ignored the event. An error becomes an opinion. |
| 0:07 | How will people react? | It is hard to guess how people will react to a piece of news. |
| 0:11 | How will people react? | BuddhiVivek creates a crowd of personas, with different ages, jobs and cultures, and lets them react. |
| 0:18 | What it can do | These are the main features. Persona generator with diversity checks. Rounds of agent interaction. Seven topic areas from finance to sports. |
| 0:29 | What it can do | Also: custom transformer with persona embeddings. React dashboard and API. |
| 0:36 | Architecture | An event comes in, and a router finds the topic. |
| 0:39 | Architecture | A generator creates the personas. |
| 0:42 | Architecture | In the arena, they react round by round, and a report sums it up. |
| 0:47 | One run, step by step | Here is one run, step by step. Send an event to the API. Classify the topic. Generate a diverse group of personas. |
| 0:57 | One run, step by step | Then: run interaction rounds with a language model. Write the prediction report. |
| 1:03 | How the code is organised | The code has 6 main parts: API, agents, simulation, custom model, dashboard and tests. |
| 1:11 | How the code is organised | The best place to start reading is the first one. Its job: fastAPI app. |
| 1:17 | Enough different opinions? | A crowd with one opinion teaches nothing. So the code measures how far the opinions are apart. |
| 1:23 | Enough different opinions? | If it is too little, it adds agents from the other side. |
| 1:27 | One round | In each round, all agents decide at the same time. That keeps a large crowd fast. |
| 1:34 | One round | But look at this. If the model fails, the agent is saved as: ignore. |
| 1:40 | Why this matters | The same happens here. So a broken connection looks like a crowd that does not care. Errors need their own label. |
| 1:48 | New life in the debate | Every ten rounds, it checks if everybody does the same. Then it adds a piece of breaking news. |
| 1:55 | Tests | All fifty nine tests pass, without a key and without internet. Fixed answers replace the model. |
| 2:02 | The project's own transformer | There is also a transformer design. It runs, but it was never trained, so it knows nothing. |
| 2:09 | Good engineering choices | Every field from the model is checked and repaired, because a model does not always follow the format. |
| 2:15 | Good engineering choices | Without Redis, the calls run directly. So a developer can start with less. |
| 2:21 | Design choices | Why is it built this way? Diversity is checked in code, not assumed. |
| 2:27 | Design choices | Another choice: runs without Redis by falling back to direct calls. |
| 2:32 | Size and tools | It is built with Python, FastAPI, PyTorch, NetworkX and Celery. |
| 2:37 | Size and tools | In total, it has about 8,912 lines of code in 92 files, and 59 automated tests. |
| 2:45 | What a reviewer should know | The full simulation was not run, because it needs a model key. |
| 2:50 | What a reviewer should know | Nobody has compared the crowd with real people. So it gives ideas, not predictions. |
| 2:56 | Run it yourself | To run it yourself, there are three commands. You find them in the README. |
| 3:01 | Run it yourself | Its status today: partial, all 59 tests pass; full simulation needs a key. |
| 3:08 | Closing card | Next: a label for errors, and one test against a real survey. |

<!-- detailed-video:end -->
