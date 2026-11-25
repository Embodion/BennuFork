"""SAM3 v2 提示库（只依赖原生指令文本与对象类别名，不含任何真值）。

PHRASES[task][label] = 该对象的候选短语（同义词、外观描述）；短语表只在 TUNING 帧上挑选。
GENERIC[task]        = 通用短语（先检测再分类、关系/颜色/外形在代码里判定时用）。
TILE[task]           = 在放大切片上再跑一遍的短语（小目标）。
EXEMPLAR[task]       = 用视觉范例（拼图 + 框提示）补检的类别：label -> 文本短语（与范例一起送入）。
"""
import re

PHRASES = {
    'organize_table': {
        'keyboard': ['computer keyboard', 'keyboard'],
        'mouse': ['computer mouse', 'mouse'],
        'alarm clock': ['alarm clock', 'clock', 'small white clock', 'small cream box'],
        'figurine': ['figurine', 'toy figure', 'cactus in pot', 'iron man figure', 'hulk figure', 'small statue'],
        'drawer': ['white drawer cabinet', 'drawer', 'white cabinet'],
        'mouse pad': ['mouse pad', 'black mat', 'black notebook', 'black rectangle'],
        'keyboard frame': ['rectangular frame outline on the table', 'rectangle outline', 'thin rectangular outline',
                           'rectangle drawn on table'],
        'stand': ['small square cushion', 'small square pad', 'small cushion', 'coaster', 'small square tile'],
    },
    'pack_objects_into_box': {
        'box': ['cardboard box', 'box'],
        'car': ['toy car', 'car', 'model car'],
        'electric_toothbrush': ['electric toothbrush', 'toothbrush', 'white toothbrush', 'white stick', 'white cylinder'],
        'hammer': ['hammer', 'tool', 'wooden handle'],
        'shoe': ['shoe', 'sneaker'],
    },
    'store_tools_in_toolbox': {
        'hammer': ['hammer', 'hammer tool'],
        'wrench': ['wrench', 'spanner', 'adjustable wrench', 'metal tool', 'black tool'],
        'pliers': ['pliers', 'plier', 'yellow pliers'],
        'tape_measure': ['tape measure', 'measuring tape', 'yellow tape measure'],
        'toolbox': ['toolbox', 'tool box', 'plastic case'],
    },
    'store_laptop_and_headphones': {
        'headphones': ['headphones', 'headset'],
        'stand': ['headphone stand', 'stand', 'wooden stand', 'wooden tray', 'desk lamp', 'hanger'],
        'laptop': ['laptop', 'notebook computer'],
        'rack': ['vertical laptop stand', 'slotted holder', 'glass holder', 'small rack', 'book stand', 'clear holder'],
    },
    'play_stacking_toy': {
        'all_pieces': ['colorful toy shape', 'stacking toy piece', 'toy piece', 'star', 'ring', 'toy block'],
        'peg base': ['peg board', 'white board with pegs', 'white board', 'white plank', 'white rectangular block',
                     'white tray'],
    },
    'stack_blocks_by_language': {'all_blocks': ['cube block', 'block', 'cube', 'small cube', 'colored block']},
    'stack_blocks': {'all_blocks': ['toy block', 'block', 'cube', 'small cube']},
    'build_tower': {'all_blocks': ['wooden block', 'block', 'cube', 'white cube', 'wooden board', 'plank',
                                   'thin wooden block', 'small wooden block', 'green triangular block',
                                   'triangular prism']},
    'fill_egg_holder': {'all_eggs': ['egg', 'white egg']},
    'put_bottles_into_dustbin': {'all_bottles': ['bottle', 'plastic bottle']},
}
COLOURS = ('blue', 'green', 'red', 'yellow', 'orange', 'cyan')
for _c in COLOURS:
    PHRASES['stack_blocks_by_language'][f'colour:{_c}'] = [f'{_c} block', f'{_c} cube']
for _k, _p in {'board': ['long flat wooden board', 'wooden board', 'plank'], 'cube': ['white cube block', 'white cube'],
               'plate': ['small thin flat wooden block', 'thin wooden block', 'small wooden block'],
               'prism': ['green triangular block', 'triangular prism']}.items():
    PHRASES['build_tower'][f'kind:{_k}'] = _p

GENERIC = {t: ['object'] for t in PHRASES}
GENERIC['general_pickup'] = ['object', 'toy', 'tool']

TILE = {
    'organize_table': ['alarm clock', 'small square cushion', 'coaster', 'figurine', 'rectangle outline', 'mouse pad'],
    'pack_objects_into_box': ['toothbrush', 'electric toothbrush', 'hammer'],
    'store_tools_in_toolbox': ['wrench', 'spanner', 'tape measure'],
    'store_laptop_and_headphones': ['headphone stand', 'slotted holder', 'vertical laptop stand'],
    'play_stacking_toy': ['peg board', 'white board with pegs'],
    'general_pickup': [],
}

EXEMPLAR = {
    'organize_table': {'alarm clock': 'alarm clock', 'stand': 'small square cushion', 'keyboard frame': 'rectangle outline',
                       'mouse pad': 'mouse pad'},
    'pack_objects_into_box': {'electric_toothbrush': 'toothbrush'},
    'store_tools_in_toolbox': {'wrench': 'wrench'},
    'store_laptop_and_headphones': {'stand': 'headphone stand', 'rack': 'slotted holder'},
    'play_stacking_toy': {'peg base': 'peg board'},
    'build_tower': {'kind:plate': 'thin wooden block'},
}

COLOR_WORDS = {'red', 'green', 'blue', 'yellow', 'orange', 'purple', 'pink', 'white', 'black', 'gray', 'grey', 'brown',
               'golden', 'gold', 'silver', 'mint', 'lavender', 'cyan', 'beige', 'dark', 'light', 'transparent', 'clear'}


def pickup_desc(instruction):
    m = re.match(r'\s*Pick up the (.+?) by \d+ ?cm\.?\s*$', instruction, re.I)
    return m.group(1) if m else instruction


def pickup_phrases(instruction):
    """general_pickup：由指令目标描述派生的短语（全描述、去颜色词、中心名词）。"""
    desc = pickup_desc(instruction).strip()
    words = desc.replace('-', ' ').split()
    out = [desc]
    no_col = ' '.join(w for w in words if w.lower() not in COLOR_WORDS)
    core = re.split(r'\s+(?:with|of)\s+', desc)[0]
    for p in (no_col, core, ' '.join(core.split()[-2:]), core.split()[-1]):
        p = p.strip()
        if p and p not in out:
            out.append(p)
    return out


GENERIC_NOUNS = {'tool', 'toy', 'object', 'thing', 'item', 'adapter', 'cup', 'box'}


def pickup_weights(instruction):
    """v2.1：短语越泛权重越低（全描述 1.0，之后每级 ×0.9）；单个泛名词（tool/toy…）0.5。"""
    w = {}
    for i, p in enumerate(pickup_phrases(instruction)):
        w[p] = 0.5 if p.lower() in GENERIC_NOUNS else 0.9 ** i
    return w


def frame_phrases(task, instruction):
    """该帧要跑的全帧短语（去重，保序）。"""
    out = []
    if task == 'general_pickup':
        out += pickup_phrases(instruction)
    for lst in PHRASES.get(task, {}).values():
        out += lst
    out += GENERIC.get(task, [])
    seen, res = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            res.append(p)
    return res


def tile_phrases(task, instruction):
    if task == 'general_pickup':
        return pickup_phrases(instruction)[:3]
    return TILE.get(task, [])
