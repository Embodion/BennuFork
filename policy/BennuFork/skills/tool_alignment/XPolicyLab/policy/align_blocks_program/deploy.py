"""Evaluation loop for align_blocks_program.

Same control points as the template loop (one ``update_obs`` + ``get_action``
per env step, ``is_episode_end`` polled at the same places so the env's
counters stay in step), with two additions that matter for this closed-loop
observation policy:

* the formal step budget and the instruction are handed to the model at trial
  start, so the policy can reserve runway for going home;
* an observation is only used once the camera buffers hold a frame.
"""


def _valid_obs(TASK_ENV, retries=3):
    obs = TASK_ENV.get_obs()
    for _ in range(retries):
        if obs is not None:
            break
        obs = TASK_ENV.get_obs()
    return obs


def _configure(TASK_ENV, model_client):
    try:
        obs = TASK_ENV.get_obs()
    except Exception:
        obs = None
    instruction = None
    if isinstance(obs, dict):
        instruction = obs.get("instruction")
    try:
        model_client.call(
            func_name="configure_episode",
            obs={"step_limit": int(getattr(TASK_ENV, "step_lim", 0) or 0), "instruction": instruction},
        )
    except Exception as exc:
        print(f"[align_blocks_program] configure_episode skipped: {exc}")


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    _configure(TASK_ENV, model_client)

    while not TASK_ENV.is_episode_end():
        obs = _valid_obs(TASK_ENV)
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)

            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break

            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)

    model_client.call(func_name="on_trial_end")


def eval_one_episode_batch(TASK_ENV, model_client):

    model_client.call(func_name="reset")
    _configure(TASK_ENV, model_client)

    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)

        chunk_size = len(actions[0])
        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]
            TASK_ENV.take_action_batch(current_action_list, env_idx_list)

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            active = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running]
            actions = [actions[i] for i in active]
            env_idx_list = [env_idx_list[i] for i in active]
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list))
