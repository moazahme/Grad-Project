# SimpleExplanation.md
### Understand your own project — taught step by step

Hi! Sit with me. I am going to teach you **your** project in the simplest way I can.

I will explain one idea at a time. Every time I use a difficult word, I will explain it right away. By the end, you will be able to explain this project to anyone — calmly and confidently.

Let's begin.

---

# Lesson 1 – What is this project?

### The problem

Imagine a software team working in **sprints**.
- A **sprint** = a short period of work, usually 1–4 weeks, where the team tries to finish a list of tasks.

At the end (or middle) of a sprint, the team leader asks:
- "Are we doing okay?"
- "Will we finish on time?"
- "What is slowing us down?"

Usually they answer these questions by *guessing* or by reading messy spreadsheets. That is slow and easy to get wrong.

### What your project does

Your project reads the team's sprint data and answers those questions **automatically**.

You give it a file. It gives you back:
- a **health score** (how well the sprint is going, 0 to 100),
- a **risk level** (High, Medium, or Low),
- a **bottleneck** (the stage where work is getting stuck),
- clear **recommendations** (what to do next),
- and even a **machine-learning prediction** as a second opinion.

### Why it is a "Decision Support System"

- A **Decision Support System (DSS)** = a tool that helps a *human* make a decision. It does **not** make the decision for them.
- Your project gives the team leader facts, reasons, and advice. The leader still decides. That is exactly what a DSS does.

### The journey: from upload to recommendation

Here is the whole trip in one picture:

```
User uploads a CSV file
        ↓
The data is cleaned (fix dates, numbers, blocked flags)
        ↓
Numbers are calculated (completion, blocked, velocity...)
        ↓
Health score + Risk level + Bottleneck are decided
        ↓
The AI writes an explanation in plain English
        ↓
A machine-learning model gives a second opinion
        ↓
Everything is combined into ONE final decision
        ↓
The dashboard shows it all on screen
```

- A **CSV file** = a simple spreadsheet saved as plain text, where columns are separated by commas. ("CSV" means *Comma-Separated Values*.)

### ✅ What you should remember
- Your project helps a team leader understand a sprint.
- It turns a messy file into clear scores, reasons, and advice.
- It *supports* decisions; the human still decides. That is why it is a DSS.

---

# Lesson 2 – How is the project organized?

Think of the project like a house with rooms. Each room has one job.

```
test/
├── app.py            ← the screen the user sees (the dashboard)
├── train_risk_model.py ← a script to train the ML model
├── core/             ← the "brain": all the thinking happens here
├── utils/            ← helpers: saving files, charts, exports, logging
├── tests/            ← automatic checks that prove the code works
├── documentation/    ← written explanations of the project
├── data/             ← files created while the app runs (history, model, logs)
├── sample_data/      ← example sprint files you can try
├── requirements.txt  ← the list of libraries the app needs
└── README.md         ← the main "how to use" page
```

Let me explain each room.

### `app.py` — the dashboard
- **What it does:** draws everything on the screen and reacts to clicks.
- **Why we need it:** the user needs a window to upload files and see results.
- **Who calls it:** *you* run it with `streamlit run app.py`. It then calls the brain (`core/`).
- It is the **presentation layer**. (*Presentation layer* = the part that shows things to the user, with no real "thinking" inside.)

### `core/` — the brain
This is the most important folder. Every important file lives here.

| File | What it does (simple) | Who calls it |
|------|------------------------|--------------|
| `analysis_service.py` | The **manager**. It runs all the steps in order. | `app.py` |
| `data_processor.py` | Loads the file, fixes messy data, maps columns. | `analysis_service`, `app.py` |
| `feature_engineering.py` | Turns rows into **numbers** (completion, blocked, velocity...). | `analysis_service` |
| `health_engine.py` | Calculates the **health score** (0–100). | `analysis_service` |
| `risk_engine.py` | Decides **High / Medium / Low** risk. | `analysis_service` |
| `bottleneck_detector.py` | Finds the **stuck stage**. | `analysis_service` |
| `recommendation_engine.py` | Writes advice based on the numbers. | `analysis_service` |
| `config.py` | One place for all the **rules and numbers** (thresholds, weights, colors). | almost everyone |
| `ai_assessment.py` | The **AI manager**: builds the full plain-English explanation. | `app.py` |
| `ai_confidence.py` | Decides how sure the AI is (Low/Medium/High). | `ai_assessment` |
| `ai_root_cause.py` | Explains **why** the scores are what they are. | `ai_assessment` |
| `ai_recommendations.py` | Advice with reason + impact + priority. | `ai_assessment` |
| `ml_features.py` | Defines the **8 numbers** the ML model learns from. | ML files |
| `ml_dataset.py` | Builds and checks a training table from history. | training script |
| `ml_synthetic.py` | Creates **fake but realistic** sprints for training. | training script |
| `ml_model.py` | Trains the Decision Tree and saves it. | training script |
| `ml_predictor.py` | Loads the saved model and makes a prediction. | `app.py` |
| `decision_fusion.py` | Combines Rule + AI + ML into one answer. | `app.py` |

- A **manager file** (`analysis_service.py`) does not calculate anything itself. It just calls the other files in the right order. This is called **orchestration**. (*Orchestration* = arranging steps in the correct order, like a conductor leading an orchestra.)

### `utils/` — the helpers
- `file_handler.py` — finds the right folders and paths.
- `history_storage.py` — saves and loads past sprints (in a JSON file).
- `export_handler.py` — makes the downloadable **PDF** and **CSV** reports.
- `visualizations.py` — draws the charts.
- `logging_config.py` — writes a log file of what happened.
- A **JSON file** = a simple text file that stores data in a `{ "key": value }` shape. Easy to read and write.

### `tests/` — the safety net
- Small programs that run your real code and check the answers are correct.
- **Why we need them:** so you can change code later and instantly know if you broke something.

### `documentation/` — the written guides
- `SRS.md`, `system_documentation.md`, `ml_model.md`, `ml_preparation.md`.
- These are the formal write-ups. (This file you are reading is the *friendly* version.)

### `data/` — created while running
- `data/history/` — your saved sprints.
- `data/ml/` — the trained model and its training table.
- `data/logs/` — the log file.
- These are **not** source code. They are made by the program. That is why they are git-ignored.

### ✅ What you should remember
- `app.py` = the screen. `core/` = the brain. `utils/` = helpers. `tests/` = safety net.
- `analysis_service.py` is the manager that runs every step.
- `config.py` holds all the important numbers in one place.

---

# Lesson 3 – Follow one CSV file

Let's pretend you uploaded one file called `my_sprint.csv`.
Watch what happens to it, step by step.

```
my_sprint.csv
     ↓  (1) load_data        → read the file into a table
     ↓  (2) validate/map      → check columns, rename if needed
     ↓  (3) clean_data        → fix dates, numbers, blocked flags
     ↓  (4) compute_features  → turn rows into numbers
     ↓  (5) health/risk/bottleneck → decide scores
     ↓  (6) recommendations   → write advice
     ↓  (7) AI assessment     → explain in plain English
     ↓  (8) ML prediction     → second opinion
     ↓  (9) decision fusion   → one final answer
     ↓  (10) dashboard        → show everything
```

### Step 1 – Load the file
- `data_processor.load_data` reads your CSV (or Excel) into a **DataFrame**.
- A **DataFrame** = a table in the computer's memory, with rows and columns, from the `pandas` library.

### Step 2 – Check and map columns
- The system needs these columns: `task_id, status, story_points, assignee, created_date, blocked, stage` (and optional `completed_date`).
- If your headers are different (like `Points` instead of `story_points`), a **column mapping** screen appears so you can match them.
- **Column mapping** = telling the system "my column X means your field Y."

### Step 3 – Clean the data
- Dates become real dates. Story points become real numbers. `blocked` becomes true/false.
- Missing values get safe defaults (for example, a missing assignee becomes "Unassigned").
- Rows with no `task_id` are dropped.

### Step 4 – Calculate features
- `feature_engineering.compute_features` turns the table into **numbers** (we cover them in Lesson 4).
- A **feature** = one measured number that describes the sprint (like completion ratio).

### Step 5 – Decide the scores
- `health_engine` → health score (0–100).
- `risk_engine` → risk level (High/Medium/Low) + a risk score.
- `bottleneck_detector` → which stage is stuck.

### Step 6 – Write recommendations
- `recommendation_engine` looks at the numbers and writes advice, like "Resolve blockers urgently."

### Step 7 – AI explanation
- `ai_assessment` reads the results and writes a human paragraph, a short summary, root causes, and a confidence level.

### Step 8 – ML prediction
- `ml_predictor` loads the trained Decision Tree and predicts the risk level as a **second opinion**.

### Step 9 – Decision fusion
- `decision_fusion` combines the rule result + AI + ML into one final decision. The rule result is always the boss.

### Step 10 – Dashboard
- `app.py` shows all of this on screen with numbers, charts, and text.

### ✅ What you should remember
- The file goes: **load → clean → numbers → scores → advice → AI → ML → fusion → screen**.
- Each step is done by one file in `core/`.
- The manager (`analysis_service`) runs steps 3–6 together.

---

# Lesson 4 – Analytics Engine (every metric)

A **metric** = a number that measures something about the sprint.
Let's learn each one with a small example. Imagine a sprint with these tasks:

| Task | Status | Story Points | Blocked | Stage |
|------|--------|-------------|---------|-------|
| T1 | Done | 5 | no | Dev |
| T2 | Done | 3 | no | Test |
| T3 | In Progress | 8 | yes | Dev |
| T4 | To Do | 4 | no | Dev |

Total tasks = 4. Total story points = 5+3+8+4 = **20**.

### Story Points
- **What:** a number guessing how much effort a task needs (not hours — relative size).
- **Why:** bigger tasks count more than tiny ones.
- **How:** it comes straight from your file.
- **Why it matters:** all the "work done" math is based on story points, not just task counts.

### Completion Ratio
- **What:** how much of the planned work is finished.
- **How:** completed story points ÷ total story points.
- **Example:** Done tasks are T1 (5) + T2 (3) = 8 points done. 8 ÷ 20 = **0.40 (40%)**.
- **Why it matters:** it is the strongest signal of whether the sprint is on track.

### Velocity
- **What:** how many story points the team actually finished.
- **How:** sum of story points of completed tasks. Here = **8**.
- **Why it matters:** it shows the team's real output. (In your project, velocity equals completed story points.)

### Blocked Ratio
- **What:** the share of tasks that are stuck.
- A **blocked task** = a task that cannot move forward (waiting on something).
- **How:** blocked tasks ÷ total tasks. Here T3 is blocked → 1 ÷ 4 = **0.25 (25%)**.
- **Why it matters:** many blocked tasks = slow sprint.

### Average Completion Time
- **What:** the average number of days a finished task took.
- **How:** for each Done task, (completed date − created date). Then take the average.
- **Safety rule:** if a date is wrong (finished *before* it started), that duration is set to **0** so the average is never negative.
- **Why it matters:** long times can warn you about slow processes.

### Work in Progress (WIP)
- **What:** how many tasks are being worked on right now and are **not** blocked.
- **Why it matters:** too many tasks at once spreads the team thin.

### Health Score
- **What:** one number (0–100) for the overall sprint, where higher is better.
- **How:** three parts, added with weights (a **weight** = how important a part is):
  - 40% → completion ratio
  - 30% → "unblocked" amount (1 − blocked ratio)
  - 30% → throughput (completed tasks ÷ total tasks)
- A **weighted sum** = multiply each part by its weight, then add them.
- **Important detail:** the third part is **throughput** (task count), *not* completion again. So a sprint that finishes many small tasks scores differently from one that finishes a few big ones.
- **Why it matters:** it gives a quick, single "how are we doing" number.

### Risk Score
- **What:** a number (0–100) for how risky the sprint is, where higher is worse. It comes with a label: High, Medium, or Low.
- **How:** based mainly on completion ratio, then adjusted for blocked work and WIP (full details in Lesson 5).
- **Why it matters:** it tells the leader how worried to be.

### ✅ What you should remember
- Most metrics start from **story points** and **task counts**.
- Completion ratio is the most important signal.
- Health = 40% completion + 30% unblocked + 30% throughput.

---

# Lesson 5 – Rule Engine

The **rule engine** is the part that decides risk using fixed rules (in `risk_engine.py`).
A **rule** = a clear "if this, then that" sentence.

### How it decides the risk level
It looks first at the **completion ratio**:

```
if completion < 0.60        → High risk
if completion 0.60 to 0.80  → Medium risk
if completion ≥ 0.80        → Low risk
```

Then it checks blocked work, which can make things worse:

```
if blocked ratio > 0.30     → force High risk
if blocked ratio > 0.15     → add points to the risk score
if WIP is more than half    → add a few more risk points
```

- **Example:** completion = 40% → already **High**. If 35% of tasks are also blocked, it stays High and the score climbs higher.
- **Example:** completion = 90%, nothing blocked → **Low** risk.

### Why are there thresholds?
- A **threshold** = a line you cross that changes the answer (like 0.60 for completion).
- Thresholds turn a fuzzy feeling ("kind of behind") into a clear label ("High risk").
- They make the system **consistent**: the same input always gives the same answer.

### Why use rules instead of AI here?
- Rules are **transparent**. (*Transparent* = you can see exactly why it decided.)
- You can explain every decision to your professor: "It's High because completion is below 60%."
- Rules do not need training data, and they never surprise you.
- This is perfect for a tool that people must *trust*.

### ✅ What you should remember
- The rule engine uses simple "if" thresholds, mainly on completion ratio.
- Blocked work and WIP can push the risk up.
- Rules are used because they are clear, consistent, and easy to explain.

---

# Lesson 6 – Explainable AI

### What is Explainable AI?
- **Explainable AI (XAI)** = AI that not only gives an answer, but also tells you **why**, in a way you can check.
- In your project, the XAI layer reads the numbers and writes plain-English explanations.

### Why is it different from ChatGPT?
- ChatGPT is a **large language model** that *generates* text and can make things up.
- Your XAI does **not** invent. It only describes the real numbers the system already calculated.
- **Example:** it will say "Risk is High because completion is 40%, below the 60% threshold." Every word is backed by a real number. Nothing is guessed.

### How are recommendations created?
- `ai_recommendations.py` checks the same thresholds as the rules.
- For each problem it builds three things:
  - **reason** — the number that triggered it,
  - **expected impact** — what gets better if you act,
  - **priority** — High, Medium, or Low.
- **Example:** "Run a blocker-resolution session (reason: 40% blocked, above 30%; impact: lowers the main driver of High risk; priority: High)."

### How is confidence calculated?
- `ai_confidence.py` runs **4 simple checks**:
  1. Are there enough tasks? (at least 10)
  2. Are story points present? (so completion means something)
  3. Do health and risk agree? (no strange contradiction)
  4. Do completion and throughput roughly match?
- Score the checks:
  - 4 passed → **High** confidence
  - 2–3 passed → **Medium**
  - 0–1 passed → **Low**
- **Example:** a tiny 3-task sprint fails check 1, so confidence drops — even if it looks healthy.

### How are root causes generated?
- A **root cause** = the real reason behind a score.
- `ai_root_cause.py` finds which part hurt the health score the most, and which rule caused the risk level.
- **Example:** "The health score is most limited by story-point completion (it gives only 16 of a possible 40 points)."

### ✅ What you should remember
- XAI explains the numbers; it never invents.
- That is the big difference from ChatGPT.
- Recommendations always have a reason, an impact, and a priority.

---

# Lesson 7 – Machine Learning

### Why do we have Machine Learning?
- **Machine Learning (ML)** = teaching a computer to find patterns from examples, instead of being given rules.
- Your project adds an ML model as a **second opinion** next to the rules.

### Why a Decision Tree?
- A **Decision Tree** = a model that asks yes/no questions and follows branches to an answer, like a flowchart.
- We chose it because:
  - it is **easy to read** (you can see the questions it asks),
  - it works well with **small data**,
  - it needs **no complicated preparation** (numbers go straight in),
  - it can show **feature importance** (next section).
- For a project about *explainability*, a clear model beats a mysterious one.

```
        completion < 0.6 ?
        /            \
      yes             no
       |               |
   High risk      blocked > 0.3 ?
                   /        \
                 yes         no
                  |           |
              High risk    Low/Medium
```
(That is the *idea* of a tree — your real tree is built automatically.)

### How was it trained?
- **Training** = showing the model many examples so it learns the pattern.
- You run `python train_risk_model.py`. It:
  1. makes **300 fake sprints**,
  2. builds a clean table of the 8 features + the correct risk label,
  3. trains the Decision Tree,
  4. checks its accuracy,
  5. saves the model to `data/ml/model/`.

### What is synthetic data?
- **Synthetic data** = fake but realistic data that the computer creates.
- We need it because real sprint history is too small to train on.
- Your generator keeps the numbers **realistic** (for example, velocity matches completed story points) and labels each fake sprint using the **real rule engine**.

### Why is the ML model only "advisory"?
- **Advisory** = it gives an opinion, but does not decide.
- The labels it learned came from the rules, so the model basically **copies the rules**. That is why it scores almost 100% — not because it predicts the future.
- It becomes truly predictive only after training on **real sprint outcomes**. Until then, the **rules stay the boss**.

### What is Feature Importance?
- **Feature importance** = how much each input number influenced the model's decisions.
- Your model leans mostly on **health_score, completion_ratio, and blocked_ratio**.
- **Why it matters:** it proves the model is looking at sensible things, and it matches what the rules use.

### ✅ What you should remember
- ML is a second opinion, trained on synthetic data.
- A Decision Tree was chosen because it is clear and simple.
- It is advisory because it copies the rules for now; the rules remain authoritative.

---

# Lesson 8 – Decision Fusion

### Why combine Rule + AI + ML?
- Each part is good at one thing:
  - **Rules** → trusted, exact decision.
  - **AI** → clear explanation + confidence.
  - **ML** → a second opinion.
- **Decision Fusion** = mixing them into one clean result so the user is not confused by three separate answers.
- It produces: **Final Decision, Overall Confidence, Agreement Status, Unified Recommendation.**

### Why is the Rule Engine always trusted?
- The rules are transparent and consistent. The ML model is still a surrogate (a copy).
- So the **final decision is always the rule engine's risk level**. ML can never override it.

### What happens when ML disagrees?
- The system does **not** hide it. It shows both and tempers confidence.

```
Rule says: High   |   ML says: High   → "Agreement"  → confidence can go UP
Rule says: High   |   ML says: Low    → "Disagreement" → confidence goes DOWN,
                                          final answer stays High (rules win)
Rule says: Medium |   ML not trained  → "ML Unavailable" → decision stands on rules + AI
```

- **Example:** if the rules say High and the ML strongly agrees, the user sees "Agreement" and higher confidence — a nice reassurance. If they disagree, the screen clearly says the ML is only advisory.

### ✅ What you should remember
- Fusion = one clean answer from three sources.
- The rule engine always wins the final decision.
- Disagreement is shown honestly and lowers confidence.

---

# Lesson 9 – Dashboard

You open the app and see a sidebar on the left and a main area on the right.

### The sidebar (left side)
- **Navigation:** switch between "Decision Dashboard" and "System Architecture."
- **Data Upload:** upload a CSV/Excel, or tick "Use Sample Data," or batch-import many files.
- **Sprint Name**, **Save to Sprint History**, and **Clear Sprint History** buttons.

### The main dashboard (top to bottom)
1. **Overview** — the headline numbers: health, risk, completion, blocked. Read this first.
2. **Decision Support** — the fused result: rule risk, ML prediction, agreement, overall confidence, the executive recommendation, and **feature importance** (a bar chart of what the model cares about). Also a "Performance & Model Info" box (analysis time, prediction time, number of tasks, number of features, model version, training date).
3. **AI Insights** — the plain-English executive summary, root causes, key insights, and recommended actions.
4. **Machine Learning Prediction** — the ML risk, its confidence, the rule risk, and whether they agree.
5. **Sprint Metrics** — a table of all the numbers, plus progress bars.
6. **Risk Analysis** — the risk reasons and a risk-score bar.
7. **Bottleneck Analysis** — the stuck stage, plus a bar chart of tasks per stage.
8. **Recommendations** — the full numbered advice list.
9. **Visual Analysis** — pie and bar charts (task status, story points, completed vs remaining, blocked vs unblocked).
10. **Historical Comparison** — line/bar charts comparing past sprints (needs at least 2 saved).
11. **Export** — download a CSV of metrics or a PDF report.

### How to read the charts (simple)
- **Pie chart** = a circle split into slices; each slice is a share of the whole (e.g., done vs remaining).
- **Bar chart** = taller bar means a bigger number (e.g., tasks per stage).
- **Line chart** = shows a number going up or down over time (e.g., health across sprints).
- **Green** usually means good, **yellow** means caution, **red** means danger.

### ✅ What you should remember
- Read top to bottom: Overview → Decision Support → AI Insights.
- Decision Support is your "one screen" summary.
- Charts use green/yellow/red so you can read them at a glance.

---

# Lesson 10 – Testing

### Why we created tests
- A **test** = a small program that runs your real code and checks the answer is correct.
- They let you change code and instantly see if anything broke. They also prove to your professor that the project actually works.
- Your project has **57 tests**, and they all pass.

### Unit Tests
- A **unit test** checks **one small piece** alone (one function).
- **Example:** give the health engine a perfect sprint and check it returns exactly 100.
- You have these for health, risk, bottleneck, recommendations, ML, fusion, and config.

### Integration Tests
- An **integration test** checks that **several pieces work together**.
- **Example:** load a real sample CSV, run the whole pipeline, and check the final result has all the right parts.
- One integration test even proves the AI and ML layers **do not change** the analytics numbers.

### End-to-End (E2E) Tests
- An **E2E test** checks the **full journey**, including saving history and exporting files.
- **Example:** analyze → save to history → load it back → export a PDF and check it is a real PDF.

### Regression Tests
- A **regression** = when an old bug comes back.
- A **regression test** locks in a fix so the bug can never return.
- **Example:** you had a bug where velocity was saved as text and crashed the page. There is now a test that fails if that ever happens again.

### Performance Tests
- These check **speed and memory**.
- **Example:** analyze 5,000 tasks and confirm it finishes fast (it does — about 10 milliseconds).

### What the 57 tests prove
- The math is correct.
- The whole pipeline works from file to result.
- The AI/ML layers never corrupt the analytics.
- The known bugs are fixed and locked.
- The system is fast.

### ✅ What you should remember
- Unit = one piece. Integration = pieces together. E2E = full journey. Regression = stop old bugs.
- 57 passing tests = strong proof the project is reliable.

---

# Lesson 11 – Questions I should know (with simple answers)

Read the question, then the answer. Do not memorize word-for-word. Understand the idea, then say it in your own words.

**1. What is this project in one sentence?**
A tool that reads sprint data and tells a team leader how healthy and risky the sprint is, with clear reasons and advice.

**2. What is a sprint?**
A short work period (1–4 weeks) where a team tries to finish a set of tasks.

**3. What is a Decision Support System?**
A tool that helps a person decide. It gives facts and advice; the human still makes the choice.

**4. Why is your project a DSS and not an automation tool?**
Because it never acts on its own. It only advises the team leader.

**5. What file does the user upload?**
A CSV or Excel file of sprint tasks.

**6. What columns are required?**
task_id, status, story_points, assignee, created_date, blocked, stage. completed_date is optional.

**7. What if the user's columns have different names?**
A column-mapping screen lets them match their columns to the system's fields.

**8. What is a DataFrame?**
A table in memory (rows and columns) from the pandas library.

**9. What happens in data cleaning?**
Dates become real dates, points become numbers, blocked becomes true/false, missing values get defaults, and rows without a task_id are removed.

**10. What is a feature?**
One measured number that describes the sprint, like completion ratio.

**11. How is completion ratio calculated?**
Completed story points divided by total story points.

**12. What is velocity?**
The total story points the team finished. In this project, it equals completed story points.

**13. What is the blocked ratio?**
Blocked tasks divided by total tasks.

**14. What is a story point?**
A number for how much effort a task needs (relative size, not hours).

**15. How is the health score calculated?**
40% completion + 30% unblocked work + 30% task throughput, giving 0–100.

**16. Why is the "throughput" part important?**
So health is not just completion twice. It rewards finishing many tasks, not only big ones.

**17. How does the system decide High risk?**
Mainly if completion is below 60%, or if more than 30% of tasks are blocked.

**18. What is a threshold?**
A line that, when crossed, changes the answer — like 0.60 for completion.

**19. Why use rules instead of AI for risk?**
Rules are transparent and consistent, and you can explain every decision.

**20. What is a bottleneck?**
A stage where work piles up or gets stuck.

**21. How is the bottleneck found?**
By checking which stage has the highest share of blocked tasks, or the highest task concentration.

**22. Why ignore stages with fewer than 3 tasks?**
Because a tiny stage (like 1 blocked task) is not meaningful and should not dominate the result.

**23. What is Explainable AI?**
AI that explains *why* it gave an answer, using checkable facts.

**24. How is your AI different from ChatGPT?**
It does not invent text. It only describes the real numbers already calculated.

**25. How are recommendations built?**
Each one has a reason (the number), an expected impact, and a priority.

**26. How is AI confidence decided?**
Four checks (enough tasks, estimates present, health/risk agree, completion≈throughput). 4 → High, 2–3 → Medium, 0–1 → Low.

**27. What is a root cause?**
The real reason behind a score, like which part lowered the health most.

**28. Why did you add Machine Learning?**
To provide a data-driven second opinion next to the rules.

**29. What is a Decision Tree?**
A model that asks yes/no questions and follows branches to a decision, like a flowchart.

**30. Why a Decision Tree and not a neural network?**
It is simple, readable, works on small data, and shows feature importance.

**31. What is training?**
Showing a model many examples so it learns the pattern.

**32. What is synthetic data?**
Fake but realistic data the computer creates because real history is too small.

**33. How do you keep synthetic data realistic?**
By preserving relationships (e.g., velocity equals completed points) and labeling with the real rule engine.

**34. Why is the ML model only advisory?**
Its labels come from the rules, so it copies them. The rules stay the final authority.

**35. Why does the model score near 100%?**
Because the labels are rule-made, so the task is easy. That is honesty, not real prediction power.

**36. What is feature importance?**
How much each input number influenced the model's decisions.

**37. Which features matter most to your model?**
Health score, completion ratio, and blocked ratio.

**38. What is Decision Fusion?**
Combining the rule result, the AI, and the ML into one clear final answer.

**39. Which one wins the final decision?**
Always the rule engine.

**40. What if ML disagrees with the rules?**
The screen shows the disagreement, lowers confidence, and keeps the rule answer.

**41. What does "Agreement Status" mean?**
Whether the ML prediction matches the rule decision: Agreement, Disagreement, or ML Unavailable.

**42. What does the dashboard show first?**
The Overview: health, risk, completion, blocked.

**43. What is in the Decision Support section?**
Rule risk, ML prediction, agreement, overall confidence, the executive recommendation, feature importance, and performance info.

**44. How do you export a report?**
The Export section offers a CSV of metrics and a PDF summary.

**45. Where is past data stored?**
In a JSON file under data/history/. No database is needed.

**46. Why no database?**
It is a single-user tool; a simple file is enough and easier to run.

**47. What is config.py for?**
It holds all the thresholds, weights, and colors in one place, so changes are easy and consistent.

**48. What does config validation do?**
It checks at startup that the numbers make sense (weights add to 1, thresholds in order) and stops if not.

**49. What is logging?**
Writing a record of what happened (analysis, predictions, warnings, errors) to a log file.

**50. Why do you have tests?**
To prove the code is correct and to catch new bugs early. You have 57 passing tests.

**51. What is a unit test vs an integration test?**
Unit tests one piece alone; integration tests several pieces working together.

**52. What is a regression test?**
A test that stops a fixed bug from coming back.

**53. What was one real bug you fixed?**
Velocity was saved as text and crashed the history page; it is now normalized to a number and covered by a test.

**54. Is the project fast?**
Yes — it analyzes 5,000 tasks in about 10 milliseconds.

**55. What are the project's main limitations?**
The ML is a surrogate (not trained on real outcomes), storage is single-user, and there is no login.

**56. What would you build next if this were a company product?**
Retrain the model on real sprint outcomes so it truly predicts, not just copies the rules.

**57. What is the strongest engineering idea in your project?**
A trusted rule-based core, with AI and ML layered on top that explain and advise but never override it.

### ✅ What you should remember
- Answer with the **idea**, not memorized words.
- If you forget a number, explain the concept; that is enough.
- Your safest, strongest sentence: *"The rules decide, the AI explains, the ML advises, and the human chooses."*

---

## Final words

You built a layered system:
- a **trusted rule core**,
- an **AI layer that explains**,
- an **ML layer that advises**,
- a **fusion layer that combines them**,
- a **dashboard that shows it**,
- and **57 tests that prove it works**.

Walk in calm. You understand this. You can explain every part now. Good luck. 🎓
