# 导入正则表达式模块，用于从模型文本输出中匹配多选题答案。
import re
# 导入 PyTorch，用于处理 logits、排序和 mask。
import torch


# 用正则表达式检查模型在多选题任务上的输出是否包含正确选项。
# Used to check our models performance on multiple choice tasks. This can also be done in a more involved way with e.g. LLM-as-a-judge
def check_multiple_choice_with_regex(model_outputs, correct_answers):
    # 存放每个样本是否答对的布尔结果。
    results = []
    # 逐个遍历模型输出和对应标准答案。
    for model_output, correct_answer in zip(model_outputs, correct_answers):
        # Strip any trailing newlines and convert to uppercase
        # 去掉标准答案末尾换行，并统一转成大写，便于和模型输出匹配。
        correct_answer = correct_answer.rstrip('\n').upper()

        # Look for the answer letter at the beginning of a line or as the last word
        # 构造几类常见答案格式的正则表达式，例如 A、A.、A)、(A)。
        patterns = [
            # 匹配独立答案字母，例如 "A"。
            rf"\b{correct_answer}\b",  # Word boundary around the answer letter
            # 匹配答案字母后跟标点，例如 "A."、"A,"、"A)"。
            rf"\b{correct_answer}[.,)]",  # Answer followed by punctuation
            # 匹配括号内包含答案字母的情况，例如 "(A)" 或 "(option A)"。
            rf"\(.*{correct_answer}.*\)",  # Answer within parentheses
        ]

        # 记录当前样本是否匹配到正确答案。
        match_found = False
        # 逐个尝试匹配不同答案格式。
        for pattern in patterns:
            # 只要模型输出中出现某个正则匹配，就认为该样本答对。
            if re.search(pattern, model_output):
                # 标记匹配成功。
                match_found = True
                break  # Exit inner loop once a match is found
        # 把当前样本的判断结果加入列表。
        results.append(match_found)
    # 返回所有样本的布尔结果列表。
    return results


# 对 logits 应用 top-k 和/或 top-p 过滤，供自回归生成采样使用。
def top_k_top_p_filtering(logits, top_k=0, top_p=1.0, filter_value=-float('Inf')):
    """
    Apply top-k and/or nucleus (top-p) filtering to logits.
    """
    # 防止 top_k 大于词表大小，避免 torch.topk 报错。
    top_k = min(top_k, logits.size(-1))  # Safety

    # 如果 top_k 大于 0，则只保留概率最高的 k 个 token。
    if top_k > 0:
        # Remove all tokens with a probability less than the top-k tokens
        # 找出低于第 k 大 logit 的位置，这些 token 会被屏蔽。
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        # 把需要移除的 token logit 设为负无穷，使 softmax 后概率接近 0。
        logits = logits.masked_fill(indices_to_remove, filter_value)

    # 如果 top_p 小于 1，则启用 nucleus sampling，只保留累计概率不超过 top_p 的候选集合。
    if top_p < 1.0:
        # 按 logit 从大到小排序，方便计算从高概率到低概率的累计概率。
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        # 对排序后的 logits 做 softmax 并计算累计概率。
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)

        # Remove tokens with cumulative probability above top_p
        # 标记累计概率超过 top_p 的位置，这些 token 会被移除。
        sorted_indices_to_remove = cumulative_probs > top_p

        # Always keep the first token
        # 始终保留最高概率 token，避免所有 token 都被过滤。
        sorted_indices_to_remove[..., 0] = False

        # 把排序后位置的移除 mask scatter 回原始词表顺序。
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        # 将需要移除的原始 logits 位置设为负无穷。
        logits = logits.masked_fill(indices_to_remove, filter_value)

    # 返回过滤后的 logits，后续再 softmax 或 argmax。
    return logits
