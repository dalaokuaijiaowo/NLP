def load_dict(filename):
    """加载词典文件（GBK编码），返回词语集合"""
    word_set = set()
        # 词典使用GBK编码（ANSI）
    with open(filename, 'r', encoding='gbk') as f:
        line_count = 0
        for line in f:
            line = line.strip()
            if line:
                    # 只取词语部分（第一个字段）
                parts = line.split()
                word = parts[0]
                word_set.add(word)
                
            line_count += 1
            if line_count % 100000 == 0:
                print(f"已加载 {line_count} 行...")
            
        print(f"词典加载完成，共 {len(word_set)} 个词语")
        return word_set


def load_sentence(filename):
    """加载测试文本文件（UTF-8编码）"""
        # 测试文本使用UTF-8编码
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read().strip()
        print("测试文本加载成功（UTF-8编码）")
        print(f"实际读取内容: '{content}'")
        print(f"文本长度: {len(content)} 个字符")
        return content

def FMM(word_dict, sentence):
    """
    正向最大匹配（FMM）
    word_dict: 词典（集合）
    sentence: 要分词的句子
    """
    fmmresult = []
    # 词典中最长词长度
    max_len = max([len(item) for item in word_dict])
    start = 0
    
    while start < len(sentence):
        # index的初始值为start的索引+词典中元素的最大长度或句子末尾
        index = min(start + max_len, len(sentence))
        
        for i in range(max_len):
            # 当分词在字典中时或分到最后一个字时，将其加入到结果列表中
            word = sentence[start:index]
            if (word in word_dict) or (len(word) == 1):
                fmmresult.append(word)
                start = index
                break
            # 正向时index每次向句尾减一位
            index -= 1
        else:
            # 如果没有匹配到，单独处理一个字符
            fmmresult.append(sentence[start:start+1])
            start += 1
            
    return fmmresult

def RMM(word_dict, sentence):
    """
    逆向最大匹配（RMM）
    word_dict: 词典
    sentence: 句子
    """      
    rmmresult = []
    # 词典中最长词长度
    max_len = max([len(item) for item in word_dict])
    start = len(sentence)
    
    while start > 0:
        # 逆向时index的初始值为start的索引-词典中元素的最大长度或句子开头
        index = max(start - max_len, 0)
        
        for i in range(max_len):
            # 当分词在字典中时或分到最后一个字时，将其加入到结果列表中
            word = sentence[index:start]
            if (word in word_dict) or (len(word) == 1):
                rmmresult.insert(0, word)
                start = index
                break
            # 逆向时index每次向句头加一位
            index += 1
        else:
            # 如果没有匹配到，单独处理一个字符
            rmmresult.insert(0, sentence[start-1:start])
            start -= 1
            
    return rmmresult

def BM(word_dict, sentence):
    """双向最大匹配"""
    if not sentence:
        return []
        
    res1 = FMM(word_dict, sentence)
    res2 = RMM(word_dict, sentence)
    
    if len(res1) == len(res2):
        if res1 == res2:
            return res1
        else:
            res1_sn = len([i for i in res1 if len(i) == 1])
            res2_sn = len([i for i in res2 if len(i) == 1])
            return res1 if res1_sn < res2_sn else res2
    else:
        return res1 if len(res1) < len(res2) else res2

def main():
    # 文件路径
    dict_file = "dict_cn.txt"
    text_file = "测试文本.txt"
    
    # 加载词典（GBK编码）
    print("正在加载词典（GBK编码）...")
    word_dict = load_dict(dict_file)
      
    # 加载测试文本（UTF-8编码）
    print("\n正在加载测试文本（UTF-8编码）...")
    sentence = load_sentence(text_file)
       
    # 进行分词
    print("\n" + "="*50)
    print("正向最大匹配结果:")
    fmm_result = FMM(word_dict, sentence)
    print(" / ".join(fmm_result))
    
    print("\n逆向最大匹配结果:")
    rmm_result = RMM(word_dict, sentence)
    print(" / ".join(rmm_result))
    
    print("\n双向最大匹配结果:")
    bm_result = BM(word_dict, sentence)
    print(" / ".join(bm_result))
    
    # 统计信息
    print("\n" + "="*50)
    print("统计信息:")
    print(f"FMM分词数: {len(fmm_result)}")
    print(f"RMM分词数: {len(rmm_result)}")
    print(f"BM 分词数: {len(bm_result)}")

if __name__ == "__main__":
    main()