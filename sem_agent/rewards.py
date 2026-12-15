"""Training only. This is the only module that reads simulator ground truth."""

from sem_fastgym.actions import Action as StockAction
from sem_fastgym.rewards import OracleRewardConfig, calculate_oracle_reward
from sem_fastgym.simulator import LEFT_AREA, TRUNCATED, SEMSimulator


class OracleReward:
    """Match SEMFastGym on the raw-image simulator, including terminal attempts."""

    def __init__(self, config: OracleRewardConfig):
        self.config = config

    def reset(self, sim: SEMSimulator):
        farthest = sum(sim._grid_images.half)
        target = self.config.shaping_normalize_to
        self.scale = target / farthest if target and farthest else 1.0
        self.previous = sim._pos_offset
        self.bonus_given = False

    def after_step(self, sim: SEMSimulator, stop: bool, invalid: bool):
        cfg = self.config
        # The stock reward distinguishes only STOP from movement. Joint IDs are
        # outside its enum, so use the same movement sentinel as SEMFastGym.
        out = calculate_oracle_reward(
            self.previous, sim._pos_offset, (0, 0, 0),
            StockAction.STOP if stop else StockAction.FOCUS_POS_FINE,
            invalid, cfg, distance_scale=self.scale,
        )
        self.previous = sim._pos_offset
        bonus = 0.0
        if not self.bonus_given and out.next_distance == 0:
            bonus = cfg.center_entry_bonus
            self.bonus_given = True
        terminal = {LEFT_AREA: -cfg.left_area_penalty, TRUNCATED: -cfg.truncation_penalty}
        components = {"base": out.reward, "center": bonus, "terminal": terminal.get(sim.outcome, 0.0)}
        return float(sum(components.values())), components
