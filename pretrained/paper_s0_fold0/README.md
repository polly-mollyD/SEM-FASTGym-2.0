# Paper PPO, fold 0, 1.3M steps (ONNX)

Trained from scratch on the 32 training volumes of fold 0 with
`configs/cv5_fold0_paper.json`, seed 0. Method and settings are those of the
SEM-FASTGym authors. Reserve is `sem_agent/reserve.py`.

Exact STOP on 512 starts from the 8 held-out volumes (simulator, margin 2, seed 17):

| Controller | 25 frames | 50 frames |
|---|---|---|
| Agent alone | 65.0% | 85.0% |
| Agent + Reserve | 88.5% | 98.4% |

```powershell
python -m sem_agent.evaluate --paper-onnx pretrained/paper_s0_fold0 --reserve --baselines --output outputs/paper_eval
python -m sem_agent.evaluate --paper-onnx pretrained/paper_s0_fold0 --reserve --baselines --max-steps 25 --output outputs/paper_eval_25
```

Limits: Reserve was designed after looking at these 512 scenarios; the run was
picked as the best of seven on these volumes; fold 0 only; volumes are held out,
specimens may not be; simulator only.
