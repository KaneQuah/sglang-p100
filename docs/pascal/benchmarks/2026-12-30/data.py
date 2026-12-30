"""Numbers measured on 2026-12-30 at commit c852047d. Read by plot.py."""

# ctx: (label, prefill tok/s, decode tok/s, seconds to first token)
# batch: (prefill total, decode total) at 1, 2, 4, 6, 8 chats
# mixed: (setting, write tok/s per chat during prefill, longest pause s or None)
I0, I4, I16, I24, I32 = ("interval 0 (default)", "interval 4", "interval 16",
                         "interval 24", "interval 32")
C16, MC, MC16 = "interval 16, chunk 1024", "mixed chunk", "mixed chunk + interval 16"


def ctx(labels, pre, dec, ttft):
    return list(zip(labels, pre, dec, ttft))


STD = ["0.5k", "4k", "16k"]
NONE = [None] * 5

MODELS = {
    "qwen4-35b": dict(
        title="Qwen4 35B A3B", quant="UD-Q4_K_XL",
        series=["documented settings", "live settings (drafting)"],
        ctx=[ctx(STD + ["130k"], [958, 1435, 1288, 1343], [115, 109, 109, 104], [0.54, 2.9, 12.5, 97]),
             ctx(STD + ["130k"], [963, 1638, 1649, 1676], [189, 170, 161, 129], [0.55, 2.4, 9.6, 78])],
        batch=[([1476, 1403, 1481, 1453, 1473], [116, 195, 277, 242, 317]),
               ([1615, 1838, 1849, 1874, 1830], [181, 250, 290, 279, 310])],
        alone=[70, 80],
        mixed=[[(I0, 0.25, 14.32), (I4, 1.37, 1.92), (I16, 4.81, 1.87), (I32, 8.84, 2.55), (C16, 15.79, 0.84), (MC, 0.58, 3.06), (MC16, 4.93, 2.11)],
               [(I0, 0.72, 11.55), (I4, 5.11, 1.5), (I16, 21.95, 1.46), (I24, 31.17, 1.39), (I32, 17.4, 1.75), (C16, 40.32, 0.89), (MC, 1.01, 1.91), (MC16, 14.81, 1.83)]],
        note="Separate one-chat setup with the cache in system RAM: 522k-token prompt read at 757 tok/s, then 72 tok/s.",
    ),
    "ornith-35b": dict(
        title="Ornith 1.5 35B", quant="Q5_K_M",
        ctx=[ctx(STD + ["57k", "130k"], [1160, 1315, 747, 325, 159], [126, 110, 77, 38, 20], [0.44, 3.1, 22, 174, 815])],
        batch=[([1313, 1313, 1317, 1320, 1320], [126, 191, 258, 223, 294])],
        alone=[65],
        mixed=[[(I0, 0.22, 22.36), (I4, 2.04, 1.93), (I16, 7.05, 1.94), (I32, 12.56, 1.95), (C16, 12.02, 1.17), (MC, 0.74, 2.2), (MC16, 7.54, 1.91)]],
    ),
    "qwen38-27b": dict(
        title="Qwen3.8 27B", quant="UD-Q6_K",
        ctx=[ctx(["0.5k", "4k", "12.9k", "16k", "86k"], [198, 224, 182, 176, 77], [31, 30, 27, 26, 13], [2.6, 18, 71, 91, 1117])],
        batch=[([218, 221, 227, 231, 232], [31, 47, 49, 37, 48])],
        alone=[12],
        mixed=[[(I0, 1.23, 21.89), (I4, 1.32, 9.1), (I16, 1.64, 4.86), (I32, 2.33, 9.34), (C16, 2.35, 5.43), (MC, 1.34, 17.41), (MC16, 1.71, 8.86)]],
    ),
    "muse-glimmer-30b": dict(
        title="Muse Glimmer 1.5 30B", quant="Q6_K",
        ctx=[ctx(["0.65k", "4k", "16k", "106k"], [183, 206, 187, 121], [30, 29, 27, 20], [3.5, 20, 86, 872])],
        batch=[([206, 212, 213, 213, 214], [30, 43, 45, 34, 45])],
        alone=[11],
        mixed=[[(I0, 0.02, 116.17), (I4, 0.36, 5.72), (I16, 1.3, 5.64), (I32, 2.33, 5.66), (C16, 2.26, 3.19), (MC, 0.19, 10.55), (MC16, 1.39, 5.75)]],
        note="Reasons at high effort by default; long answers take correspondingly long.",
    ),
    "gpt-oss-20b": dict(
        title="GPT-OSS 20B", quant="F16, run in float32",
        ctx=[ctx(["0.6k", "4k", "16k", "30.5k"], [521, 774, 606, 511], [70, 68, 61, 55], [1.1, 5.3, 26, 60])],
        batch=[([765, 768, 773, 772, 785], [70, 100, 133, 111, 147])],
        alone=[33],
        mixed=[[(I0, 1.38, 31.34), (I4, 1.68, 3.12), (I16, 4.57, 3.11), (I32, 7.95, 3.15), (C16, 7.24, 1.84), (MC, 1.5, 3.14), (MC16, 4.83, 3.14)]],
    ),
    "gemma4-26b": dict(
        title="Gemma 4 26B A4B", quant="UD-Q4_K_XL",
        ctx=[ctx(STD + ["49k"], [347, 689, 390, 187], [81, 73, 56, 34], [1.5, 5.8, 41, 262])],
        batch=[([686, 642, 690, 691, 690], [80, 122, 158, 143, 187])],
        alone=[41],
        mixed=[[(I0, 0.07, 37.89), (I4, 0.52, 8.58), (I16, 1.78, 8.64), (I32, 3.38, 8.63), (C16, 5.06, 3.25), (MC, 0.21, 8.61), (MC16, 1.93, 8.65)]],
    ),
    "gemma4-e4b": dict(
        title="Gemma 4 E4B", quant="Q8_0",
        ctx=[ctx(STD + ["130k"], [974, 934, 537, 115], [82, 73, 52, 14], [0.5, 4.3, 30, 1127])],
        batch=[([932, 931, 930, 931, 931], [82, 137, 213, 202, 259])],
        alone=[54],
        mixed=[[(I0, 0.13, 30.4), (I4, 0.74, 5.19), (I16, 2.45, 5.2), (I32, 4.63, 5.19), (C16, 9.36, 1.53), (MC, 0.28, 5.96), (MC16, 2.64, 5.2)]],
    ),
    "inkling2-mini": dict(
        title="Inkling 2 Mini", quant="UD-Q8_K_XL",
        ctx=[ctx(STD + ["130k"], [770, 887, 749, 317], [81, 79, 73, 42], [0.7, 4.5, 21, 410])],
        batch=[([879, 872, 869, 863, 863], [81, 125, 161, 143, 189])],
        alone=[40],
        mixed=[[(I0, 0.17, 27.4), (I4, 1.58, 2.32), (I16, 4.78, 9.2), (I32, 7.13, 25.87), (C16, 8.89, 1.28), (MC, 0.5, 2.71), (MC16, 5.68, 2.3)]],
    ),
    "mistral5-nano-95b": dict(
        title="Mistral 5 Nano (NemoChonk 95B)", quant="IQ3_XXS",
        ctx=[ctx(["0.5k", "4k", "15.4k"], [253, 381, 334], [61, 62, 61], [2, 11, 46])],
        batch=[([370, 372, 380, 382, 383], [64, 91, 78, 66, 85])],
        alone=[43],
        mixed=[[(I0, 0.09, 39.73), (I4, 1.38, 2.97), (I16, 4.66, 2.96), (I32, 8.37, 3.0), (MC, 0.46, 2.96), (MC16, 4.82, 2.99)]],
        note="6 and 8 chats need --max-mamba-cache-size 40. Mixed load: 2 writing + 2 long prompts.",
    ),
    "qwen38-flash-next": dict(
        title="Qwen3.8 Flash Next", quant="GSQ-RCO IQ3_XXS",
        ctx=[ctx(["0.5k", "4k", "7k"], [165, 237, 239], [27, 21, 21], [3.1, 17, 30])],
        note="One chat only, so no batched or mixed-load results.",
    ),
}
