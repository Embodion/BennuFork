class ModelTemplate:
    """Base template for a policy/model class."""

    RED = "\033[31m"
    RESET = "\033[0m"

    def __init__(self):
        """
        Initialize the template model.
        初始化模板模型。

        Attributes / 属性:
            self.model:
                The actual model/policy object.
                实际的模型/策略对象。
        """
        self.model = None

    def _error_msg(self, msg: str) -> str:
        return f"{self.RED}[ERROR] {msg}{self.RESET}"

    def update_obs(self, obs):
        """
        Update the current observation used by the model.
        更新当前模型使用的观测。

        The policy server decodes camera colors before calling this, so
        obs["vision"][<camera>]["color"] is always an image array.
        策略服务端已完成图像解码，此处拿到的 color 一定是图像数组。
        """
        raise NotImplementedError(
            self._error_msg("update_obs() must be implemented by the user.")
        )

    def update_obs_batch(self, obs_list):
        """
        Update the current observation used by the model.
        更新当前模型使用的观测。

        Same decoding guarantee as update_obs().
        与 update_obs() 一样，图像已由服务端解码。
        """
        raise NotImplementedError(
            self._error_msg("update_obs_batch() must be implemented by the user.")
        )

    def get_action(self):
        """
        Predict or generate an action from the current observation/state.
        根据当前观测或内部状态预测/生成动作。
        """
        raise NotImplementedError(
            self._error_msg("get_action() must be implemented by the user.")
        )

    def get_action_batch(self, env_idx_list=None):
        """
        Predict or generate an action from the current observation/state.
        根据当前观测或内部状态预测/生成动作。
        """
        raise NotImplementedError(
            self._error_msg("get_action_batch() must be implemented by the user.")
        )

    def reset(self):
        pass

    def prepare_case(self, case_meta=None):
        """
        Optional hook called before an action case starts.
        在 action case 开始前调用的 hook。
        """
        pass

    def on_trial_end(self, result=None):
        """
        Optional hook called after a trial finishes.
        在单次 trial 结束后调用的 hook。
        """
        pass
