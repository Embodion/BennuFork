
TASKS = 'play_stacking_toy', 'sort_nesting_dolls_by_size', 'arrange_largest_number'


def build(task, cfg, perception):
    base = task[:-len('_random')] if task.endswith('_random') else task
    if base == 'arrange_largest_number':
        from .digits import build as b
    elif base == 'sort_nesting_dolls_by_size':
        from .dolls import build as b
    elif base == 'play_stacking_toy':
        from .stacking import build as b
    else:
        raise ValueError(f'line stack does not own {task!r}')
    return b(cfg, perception)
