# ENG 6010 Final Exam: learning-based navigation on the Unitree Go2

## YouTube videos (real Go2 runs)

* **Q1 (DreamerV3 world model):** https://youtu.be/GXwyqaWj-8w
* **Q2 (VLA navigation, SmolVLA):** https://youtu.be/aSE-5tgRA6g

Each video shows every valid real-Go2 run of that question (made by `media_youtube/make_real_run_videos.py`).

| Question | Folder | What | Report |
|---|---|---|---|
| **Q1** | [`Q1_DreamerV3_WorldModel/`](Q1_DreamerV3_WorldModel/) | A DreamerV3 world model (RSSM, symlog / two-hot, KL balancing, imagination actor-critic) that learns goal-reaching with obstacle avoidance; trained in a 2-D Go2 twin, tested in MuJoCo on held-out buildings and on the real Go2 (14/16 runs reached the goal; videos, including the dog's own camera, in `media/`); three ablation studies | `Q1_DreamerV3_WorldModel/report/Q1_report.docx` |
| **Q2** | [`Q2_VLA_Navigation/`](Q2_VLA_Navigation/) | SmolVLA (`lerobot/smolvla_base`, LeRobot 0.7.0) fine-tuned on expert demos in MuJoCo to walk to the object an instruction names ("go to the red box"); held-out scenes, placements and phrasings | `Q2_VLA_Navigation/report/Q2_report.docx` |

* **Progress and what is still running:** [`STATUS.md`](STATUS.md). **Plan and measured budgets:** [`PLAN.md`](PLAN.md).
* Each question folder has its own numbered README, training data folder with a data README, training code,
  tests, results, videos (`media/YOUTUBE.md`) and a real-dog lab checklist (`real/LAB_CHECKLIST.md`).
* **Rule for every number:** it comes from a file a script wrote, named next to the number.
* **Real dog:** nothing here was run on the real robot. Scripts that can move the dog (`real/deploy.py --link go2`)
  are for the operator, with the remote in hand; the recording scripts are sensors-only.

## Shared setup

```bash
# reference repo next to this one (imported, never changed); the path is in config.yaml (GO2_REPO)
git clone --recurse-submodules https://github.com/CDJ7/Unitree-Dog-Claude-Dog-.git ../Unitree-Dog-Claude-Dog-
python -m venv ~/venv && ~/venv/bin/pip install -r requirements.txt            # Q1
python -m venv ~/venv_vla && ~/venv_vla/bin/pip install -r requirements_vla.txt # Q2 (LeRobot)
```
`config.yaml` caps the CPU threads per process (default 2; the laptop is shared with a TurtleBot / ROS 2 terminal)
and selects MuJoCo's EGL renderer. `common/` holds the shared path setup, video writing and Word-report helpers.
