"""Exact Experiments row 5 headers from SEM_FASTGym_Tracker_Instructions.md."""

HEADERS = {
    "run_id": "Run ID",
    "owner": "Owner",
    "experiment": "Experiment / hypothesis",
    "status": "Status",
    "success_rate": "Exact success rate",
    "mean_acquisitions": "Mean counted acquisitions",
    "failure_distance": "Mean failure distance",
    "left_area_rate": "Out-of-bounds failure rate",
    "wrong_stop_rate": "Wrong STOP rate",
    "truncated_rate": "Budget exhausted rate",
    "results_check": "Results check",
    "training_hours": "Training time (hours)",
    "preprocessing": "Image preprocessing",
    "quality_features": "Image quality metrics",
    "structural_features": "Image content descriptors",
    "differential_features": "Between-image features",
    "normalization": "Feature normalization",
    "feature_dims": "Feature / observation dimensions",
    "memory": "Memory type & configuration",
    "history": "History stored & length",
    "rl_model": "RL Model Architecture",
    "rl_training_algorithm": "RL Training Algorithm",
    "action_space": "Action space & output heads",
    "delta_stop": "Delta ranges & STOP rule",
    "learning_rate": "Learning rate",
    "gamma": "Discount factor (gamma)",
    "training_settings": "Training settings",
    "n_envs": "Parallel environments",
    "rollout_steps": "Rollout steps / environment",
    "batch_size": "Minibatch size",
    "epochs": "Epochs / rollout",
    "target_timesteps": "Target timesteps",
    "actual_timesteps": "Actual timesteps",
    "actual_rollouts": "Actual rollout iterations",
    "optimizer_updates": "Actual optimizer updates",
    "seed": "Training seed",
    "split": "Train / validation / test split",
    "train_env": "Training simulator & budget",
    "shaping": "Distance metric & shaping",
    "step_cost": "Step cost",
    "center_bonus": "First center bonus",
    "correct_stop": "Correct STOP reward",
    "wrong_stop_cost": "Wrong STOP cost",
    "wrong_stop_distance": "Wrong STOP distance cost",
    "left_area_cost": "Out-of-bounds cost",
    "truncation_cost": "Budget exhaustion cost",
    "invalid_action_cost": "Invalid action cost",
    "other_rewards": "Other rewards / penalties",
    "reward_formula": "Full reward formula / rules",
    "eval_protocol": "Evaluation protocol / scenario set",
    "eval_env": "Evaluation simulator & budget",
    "n_episodes": "Evaluated episodes",
    "n_success": "Successful episodes",
    "n_wrong_stop": "Wrong STOP episodes",
    "n_left_area": "Out-of-bounds episodes",
    "n_truncated": "Budget exhausted episodes",
    "macro_success": "Macro success rate",
    "mean_success_acq": "Mean acquisitions (successes)",
    "eval_seconds": "Evaluation time (seconds)",
    "started": "Training start (UTC)",
    "finished": "Training finish (UTC)",
    "training_seconds": "Training time (seconds)",
    "hardware": "Hardware & software",
    "git_config": "Git commit & config",
    "artifacts": "Checkpoint / logs / results",
    "notes": "Notes / errors"
}

FORMULAS = {
    "success_rate", "left_area_rate", "wrong_stop_rate", "truncated_rate",
    "results_check", "training_hours",
}
OUTCOMES = {"success": "exact_success", "wrong_stop": "wrong_stop",
            "left_area": "left_area", "truncated": "truncated"}
COUNTS = {"n_episodes", *("n_" + key for key in OUTCOMES)}


def validate_counts(fields):
    if any(type(fields.get(key)) is not int or fields[key] < 0 for key in COUNTS):
        raise ValueError("Missing or invalid terminal counts")
    n = fields["n_episodes"]
    if n <= 0 or n != sum(fields["n_" + k] for k in OUTCOMES):
        raise ValueError("Episode totals do not match")
