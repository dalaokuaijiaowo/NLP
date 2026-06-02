#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语料库构建器 - 为TF-IDF关键词提取建立全局IDF词典
"""

import os
import json
import jieba
import math
from collections import Counter
import pickle
import time

class CorpusBuilder:
    def __init__(self, corpus_dir="examples"):
        self.corpus_dir = corpus_dir
        self.documents = []
        self.vocab = set()
        self.idf_dict = {}
        self.stop_words = {
            # 基础停用词
            '的', '了', '是', '在', '有', '和', '与', '或', '但', '而', '等', '为', '以', '上', '下', '中', '后', '前', '个', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '这', '那', '他', '她', '它', '我', '你', '们', '可以', '能够', '应该', '需要', '必须', '不', '没', '无', '别', '要', '会', '能', '将', '就', '都', '也', '还', '又', '再', '已', '经', '正', '把', '被', '从', '向', '往', '到', '对', '给', '让', '使', '叫', '请', '变得', '比较', '非常', '很', '更', '最', '太', '够', '差不多', '几乎', '完全', '十分', '特别', '尤其', '主要', '重要', '关键', '核心', '基本', '地', '得', '着', '过', '来', '去', '出', '进', '回', '起', '开', '关', '收', '放', '拿', '送', '带', '留', '掉', '左', '右', '东', '西', '南', '北', '间', '里', '外', '内', '今', '昨', '明', '年', '月', '日', '时', '分', '秒', '周', '天', '小时', '分钟', '秒钟', '现在', '过去', '将来', '首先', '其次', '然后', '接着', '最后', '总之', '因此', '所以', '不过', '然而', '虽然', '即使', '如果', '要是', '假如', '除非', '只要', '无论', '不管', '尽管', '还是', '或者', '以及', '另外', '此外', '而且', '并且', '同时', '因为',
            # 标点符号和特殊字符
            '，', '。', '！', '？', '；', '：', '"', '"', ''', ''', '（', '）', '（', '）', '【', '】', '《', '》', '、', '…', '——', '-', '_', '+', '=', '*', '/', '\\', '|', '<', '>', '@', '#', '$', '%', '^', '&', '(', ')', '[', ']', '{', '}', '~', '`', 
            # 数字和英文单字母
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
            # 常见无意义词汇
            '什么', '怎么', '为什么', '如何', '哪里', '哪个', '哪些', '多少', '几', '这样', '那样', '这种', '那种', '此时', '此时', '此时', '此时', '每个', '所有', '任何', '一切', '整个', '全部', '部分', '有些', '许多', '很多', '大量', '少数', '一些', '一点', '一些', '大概', '可能', '也许', '或者', '还是', '只是', '只要', '如果', '虽然', '因为', '所以', '但是', '然后', '接着', '最后', '首先', '其次', '再次', '此外', '另外', '而且', '并且', '同时', '不过', '然而', '可是', '不过', '只是', '已经', '正在', '将要', '可以', '应该', '必须', '需要', '能够', '想要', '打算', '决定', '选择', '开始', '结束', '完成', '成功', '失败', '正确', '错误', '好', '坏', '对', '错', '是', '不是', '有', '没有', '在', '不在', '来', '去', '出', '进', '上', '下', '左', '右', '前', '后', '里', '外', '内', '中', '间', '东', '西', '南', '北'
        }
    
    def load_documents(self):
        """加载语料库中的所有文档"""
        print("开始加载语料库文档...")
        jsonl_files = []
        
        # 获取所有JSONL文件
        for file in os.listdir(self.corpus_dir):
            if file.endswith('.jsonl'):
                jsonl_files.append(os.path.join(self.corpus_dir, file))
        
        print(f"找到 {len(jsonl_files)} 个JSONL文件")
        
        # 加载每个文件的内容
        for i, file_path in enumerate(jsonl_files[:100]):  # 限制前100个文件用于IDF计算
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        # 尝试解析JSONL格式
                        try:
                            json_obj = json.loads(content)
                            if 'content' in json_obj:
                                doc_content = json_obj['content'].replace('\\r', '\n')
                                self.documents.append(doc_content)
                            elif 'text' in json_obj:
                                doc_content = json_obj['text'].replace('\\r', '\n')
                                self.documents.append(doc_content)
                            else:
                                # 如果没有标准字段，将整个内容作为一个文档
                                self.documents.append(content)
                        except json.JSONDecodeError:
                            # 如果不是标准JSON，可能是纯文本
                            self.documents.append(content)
                
                if (i + 1) % 20 == 0:
                    print(f"已处理 {i + 1}/{len(jsonl_files[:100])} 个文件")
                    
            except Exception as e:
                print(f"处理文件 {file_path} 时出错: {e}")
                continue
        
        print(f"成功加载 {len(self.documents)} 个文档")
        return self.documents
    
    def tokenize_document(self, content):
        """对单个文档进行分词和过滤"""
        # 预处理：处理换行符和多余空白
        content = content.replace('\\r', '\n').replace('\r', '\n')
        # 保留换行符，但处理多余的空白
        lines = content.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if line:  # 只保留非空行
                cleaned_lines.append(line)
        content = ' '.join(cleaned_lines)
        
        # 使用jieba分词
        words = jieba.cut(content)
        
        # 过滤停用词、数字和短词 - 放宽条件以获得更多词汇
        filtered_words = []
        for word in words:
            word = word.strip()
            # 放宽条件：允许单字词，但优先保留多字词
            if (len(word) >= 1 and 
                word not in self.stop_words and 
                not word.isdigit() and  # 过滤纯数字
                word.isalnum()):  # 保留字母数字组合
                filtered_words.append(word)
        
        return filtered_words
    
    def build_vocabulary(self):
        """构建词汇表"""
        print("开始构建词汇表...")
        self.vocab = set()
        
        for i, doc in enumerate(self.documents):
            words = self.tokenize_document(doc)
            self.vocab.update(words)
            
            if (i + 1) % 20 == 0:
                print(f"已处理 {i + 1}/{len(self.documents)} 个文档")
        
        print(f"词汇表大小: {len(self.vocab)} 个词")
        return self.vocab
    
    def calculate_idf(self):
        """计算IDF（逆文档频率）"""
        print("开始计算IDF...")
        
        # 统计每个词在多少个文档中出现
        word_doc_count = Counter()
        
        for i, doc in enumerate(self.documents):
            words = self.tokenize_document(doc)
            # 去重：每个文档中同一个词只计算一次
            unique_words = set(words)
            word_doc_count.update(unique_words)
            
            if (i + 1) % 20 == 0:
                print(f"IDF计算进度: {i + 1}/{len(self.documents)}")
        
        total_docs = len(self.documents)
        
        # 计算IDF值
        for word, count in word_doc_count.items():
            # 使用平滑IDF公式: log((N + 1) / (df + 1)) + 1
            self.idf_dict[word] = math.log((total_docs + 1) / (count + 1)) + 1
        
        print(f"IDF词典构建完成，包含 {len(self.idf_dict)} 个词")
        return self.idf_dict
    
    def save_idf_dict(self, filepath="idf_dict.pkl"):
        """保存IDF词典到文件"""
        try:
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'idf_dict': self.idf_dict,
                    'vocab': self.vocab,
                    'total_docs': len(self.documents),
                    'timestamp': time.time()
                }, f)
            print(f"IDF词典已保存到 {filepath}")
        except Exception as e:
            print(f"保存IDF词典失败: {e}")
    
    def load_idf_dict(self, filepath="idf_dict.pkl"):
        """从文件加载IDF词典"""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                self.idf_dict = data['idf_dict']
                self.vocab = data['vocab']
                print(f"IDF词典已从 {filepath} 加载，包含 {len(self.idf_dict)} 个词")
                return True
        except Exception as e:
            print(f"加载IDF词典失败: {e}")
            return False
    
    def build_corpus(self, force_rebuild=False):
        """构建完整的语料库IDF词典"""
        idf_file = "idf_dict.pkl"
        
        # 如果IDF词典存在且不强制重建，直接加载
        if not force_rebuild and os.path.exists(idf_file):
            print("发现已存在的IDF词典，尝试加载...")
            if self.load_idf_dict(idf_file):
                return True
        
        # 重新构建
        print("开始构建新的IDF词典...")
        
        # 1. 加载文档
        self.load_documents()
        
        if not self.documents:
            print("没有加载到任何文档，无法构建IDF词典")
            return False
        
        # 2. 构建词汇表
        self.build_vocabulary()
        
        # 3. 计算IDF
        self.calculate_idf()
        
        # 4. 保存IDF词典
        self.save_idf_dict(idf_file)
        
        print("IDF词典构建完成！")
        return True
    
    def get_word_idf(self, word):
        """获取单词的IDF值"""
        return self.idf_dict.get(word, 1.0)  # 默认值1.0
    
    def is_stop_word(self, word):
        """检查是否为停用词"""
        return word in self.stop_words

def main():
    """测试函数"""
    builder = CorpusBuilder()
    success = builder.build_corpus(force_rebuild=True)
    
    if success:
        print("\n=== IDF词典构建测试 ===")
        print(f"词汇表大小: {len(builder.vocab)}")
        print(f"IDF词典大小: {len(builder.idf_dict)}")
        
        # 显示一些高频词的IDF值
        test_words = ['人工智能', '技术', '机器学习', '深度学习', '神经网络', 
                     '教育', '健康', '生活', '娱乐', '游戏']
        
        print("\n示例词汇的IDF值:")
        for word in test_words:
            idf_value = builder.get_word_idf(word)
            print(f"  {word}: {idf_value:.3f}")

if __name__ == "__main__":
    main()