import json
import importlib.util
import os

try:
    import jieba  # 基准分词器
except Exception as _:
    jieba = None

def load_module_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokens_to_spans(sentence: str, tokens: list[str]) -> list[tuple[int, int]]:
    spans = []
    cursor = 0
    for tok in tokens:
        length = len(tok)
        spans.append((cursor, cursor + length))
        cursor += length
    # 防御：若拼接长度与原句不一致，回退为按字符切分
    if spans and (spans[-1][1] != len(sentence)):
        spans = [(i, i + 1) for i in range(len(sentence))]
    return spans


def pr_re_f1(pred_spans: set[tuple[int, int]], gold_spans: set[tuple[int, int]]):
    tp = len(pred_spans & gold_spans)
    p = tp / len(pred_spans) if pred_spans else 0.0
    r = tp / len(gold_spans) if gold_spans else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1, tp, len(pred_spans), len(gold_spans)

def load_hmm_parameters(path: str = "hmm_states.txt"):
    with open(path, "r", encoding="utf-8") as f:
        params = json.load(f)
    array_A = params["states_matrix"]
    array_B = params["observation_matrix"]
    array_Pi = params["init_states"]
    states = ["B", "M", "E", "S"]
    return array_Pi, array_A, array_B, states


def evaluate():
    # 按路径加载本地实现
    cwd = os.path.dirname(os.path.abspath(__file__))
    fmm_mod = load_module_from_path("algo_fmm", os.path.join(cwd, "4.1.4.py"))
    hmm_mod = load_module_from_path("algo_hmm", os.path.join(cwd, "4.3.5.py"))

    # 读取测试文本
    sentence = fmm_mod.load_sentence("测试文本.txt")
    
    # 打开文件准备写入结果
    with open("对比结果.txt", "w", encoding="utf-8") as f:
        # 写入原句
        f.write("原句: " + sentence + "\n\n")
        
        # 基准分词（jieba）
        gold_tokens = list(jieba.cut(sentence))
        gold_spans = set(tokens_to_spans(sentence, gold_tokens))

        # FMM 分词
        word_dict = fmm_mod.load_dict("dict_cn.txt")
        fmm_tokens = fmm_mod.FMM(word_dict, sentence)
        fmm_spans = set(tokens_to_spans(sentence, fmm_tokens))

        # HMM 分词（Viterbi + BMES 标注）
        pi, a, b, STATES = load_hmm_parameters("hmm_states.txt")
        hmm_tags = hmm_mod.Viterbi(sentence, pi, a, b, STATES)
        hmm_tokens = hmm_mod.tag_seg(sentence, hmm_tags)
        hmm_spans = set(tokens_to_spans(sentence, hmm_tokens))

        # 写入分词结果
        f.write("=" * 60 + "\n")
        f.write("分词结果对比:\n")
        f.write("-" * 60 + "\n")
        f.write("jieba 分词结果: " + " / ".join(gold_tokens) + "\n")
        f.write("FMM   分词结果: " + " / ".join(fmm_tokens) + "\n")
        f.write("HMM   分词结果: " + " / ".join(hmm_tokens) + "\n")
        f.write("\n")

        # 评估
        fmm_p, fmm_r, fmm_f1, fmm_tp, fmm_pred, gold_n = pr_re_f1(fmm_spans, gold_spans)
        hmm_p, hmm_r, hmm_f1, hmm_tp, hmm_pred, _ = pr_re_f1(hmm_spans, gold_spans)

        # 写入评估结果
        f.write("=" * 60 + "\n")
        f.write("基准：jieba\n")
        f.write("Gold 分词数: " + str(len(gold_tokens)) + "\n")
        f.write("-" * 60 + "\n")
        f.write("FMM 评估（以 jieba 为基准）\n")
        f.write(f"预测数: {fmm_pred}  命中: {fmm_tp}  Gold: {gold_n}\n")
        f.write(f"准确率: {fmm_p:.4f}  召回率: {fmm_r:.4f}  F1: {fmm_f1:.4f}\n")
        f.write("-" * 60 + "\n")
        f.write("HMM 评估（以 jieba 为基准）\n")
        f.write(f"预测数: {hmm_pred}  命中: {hmm_tp}  Gold: {gold_n}\n")
        f.write(f"准确率: {hmm_p:.4f}  召回率: {hmm_r:.4f}  F1: {hmm_f1:.4f}\n")
        f.write("=" * 60 + "\n")
    
    # 同时在控制台输出结果（可选）
    print("结果已保存到 对比结果.txt")
    print("原句:", sentence)
    print()
    print("=" * 60)
    print("分词结果对比:")
    print("-" * 60)
    print("jieba 分词结果:", " / ".join(gold_tokens))
    print("FMM   分词结果:", " / ".join(fmm_tokens))
    print("HMM   分词结果:", " / ".join(hmm_tokens))
    print()
    print("=" * 60)
    print("基准：jieba")
    print("Gold 分词数:", len(gold_tokens))
    print("-" * 60)
    print("FMM 评估（以 jieba 为基准）")
    print(f"预测数: {fmm_pred}  命中: {fmm_tp}  Gold: {gold_n}")
    print(f"准确率: {fmm_p:.4f}  召回率: {fmm_r:.4f}  F1: {fmm_f1:.4f}")
    print("-" * 60)
    print("HMM 评估（以 jieba 为基准）")
    print(f"预测数: {hmm_pred}  命中: {hmm_tp}  Gold: {gold_n}")
    print(f"准确率: {hmm_p:.4f}  召回率: {hmm_r:.4f}  F1: {hmm_f1:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    evaluate()