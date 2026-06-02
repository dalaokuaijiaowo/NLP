import numpy as np
from numpy import *
import json


# Viterbi算法求测试集最优状态序列
def Viterbi(sentence, array_pi, array_a, array_b, STATES):
    weight = [{}]  # 动态规划表
    path = {}

    # 初始化第一个字符的概率
    for state in STATES:
        if sentence[0] not in array_b[state]:
            # 对于未登录词，使用一个很小的概率值，但不要太极端
            prob = array_pi[state] + -1000.0
        else:
            prob = array_pi[state] + array_b[state][sentence[0]]
        weight[0][state] = prob
        path[state] = [state]

    for i in range(1, len(sentence)):
        weight.append({})
        new_path = {}

        for state0 in STATES:  # state0表示sentence[i]的状态
            best_prob = -float('inf')
            best_state = None
            
            for state1 in STATES:  # states1表示sentence[i-1]的状态
                # 处理观测概率：如果字符不在词汇表中，使用适中的概率值
                if sentence[i] not in array_b[state0]:
                    obs_prob = -1000.0  # 使用适中的惩罚值
                else:
                    obs_prob = array_b[state0][sentence[i]]
                
                # 确保所有概率值都是数值类型
                prev_weight = weight[i - 1][state1] if state1 in weight[i - 1] else -float('inf')
                trans_prob = array_a[state1][state0]
                
                # 计算状态转移概率
                prob = prev_weight + trans_prob + obs_prob
                
                # 手动比较找到最大概率
                if prob > best_prob:
                    best_prob = prob
                    best_state = state1
            
            if best_state is not None:
                weight[i][state0] = best_prob
                new_path[state0] = path[best_state] + [state0]
            else:
                # 如果没有任何转移可能，使用默认值
                weight[i][state0] = -1000.0
                new_path[state0] = path[STATES[0]] + [state0]
                
        path = new_path

    # 找到最终概率最大的状态
    best_final_prob = -float('inf')
    best_final_state = None
    
    for state in STATES:
        if state in weight[len(sentence) - 1]:
            prob = weight[len(sentence) - 1][state]
            if prob > best_final_prob:
                best_final_prob = prob
                best_final_state = state
    
    if best_final_state is not None:
        return path[best_final_state]
    else:
        # 如果没有有效路径，返回默认路径（根据实际情况选择合适的状态）
        return ['S'] * len(sentence)


# 根据状态序列进行分词
def tag_seg(sentence, tag):
    word_list = []
    start = -1
    started = False

    if len(tag) != len(sentence):
        return None
    
    # 处理单个字符的情况
    if len(tag) == 1:
        word_list.append(sentence[0])
        return word_list
    
    # 确保标签序列以合理的状态结束
    if tag[-1] == 'B' or tag[-1] == 'M':
        if len(tag) > 1 and (tag[-2] == 'B' or tag[-2] == 'M'):
            tag[-1] = 'E'
        else:
            tag[-1] = 'S'
    
    # 遍历标签进行分词
    for i in range(len(tag)):
        if tag[i] == 'S':
            # 单独成词的字
            word_list.append(sentence[i])
        elif tag[i] == 'B':
            # 开始一个新词
            if started:  # 如果之前已经开始了一个词但未结束，先结束它
                word_list.append(sentence[start:i])
            start = i
            started = True
        elif tag[i] == 'E':
            # 结束当前词
            if started and start != -1:
                word = sentence[start:i+1]
                word_list.append(word)
                started = False
                start = -1
        elif tag[i] == 'M':
            # 词的中间部分，继续等待结束
            continue
    
    # 处理可能未结束的词
    if started and start != -1:
        word = sentence[start:]
        word_list.append(word)
    
    return word_list


if __name__ == '__main__':
    # 加载由训练集得到的统计数据
    pramater = json.load(open('hmm_states.txt', encoding='utf-8'))
    array_A = pramater['states_matrix']   # 状态转移概率矩阵
    array_B = pramater['observation_matrix']   # 观测状态概率矩阵
    array_Pi = pramater['init_states']  # 初始状态概率分布
    STATES = ['B', 'M', 'E', 'S']

    # 从"测试文本.txt"文件中读取测试文本
    with open('测试文本.txt', 'r', encoding='utf-8') as f:
        test = f.read().strip()
    
    tag = Viterbi(test, array_Pi, array_A, array_B, STATES)  # 使用维特比算法进行序列标注
    seg = tag_seg(test, tag)   # 由标签结果进行分词
    print('分词结果:', '/ '.join(seg))