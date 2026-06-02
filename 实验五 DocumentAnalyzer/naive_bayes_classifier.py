#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pickle
import re
import jieba
from collections import defaultdict, Counter
import math

class NaiveBayesClassifier:
    """朴素贝叶斯文本分类器"""
    
    def __init__(self):
        self.categories = {}  # 类别及其文档数量
        self.word_counts = {}  # 每个类别的词汇计数
        self.vocab = set()     # 词汇表
        self.category_log_probs = {}  # 类别的对数概率
        self.word_log_probs = {}      # 词的对数概率
        self.total_docs = 0           # 总文档数
        self.vocab_size = 0           # 词汇表大小
        
        # 预定义的类别及其关键词
        self.category_keywords = {
            '教育': ['学习', '课程', '教学', '学生', '老师', '学校', '教育', '知识', '技能', '培训', '练习', '考试', '作业', '论文', '研究', '学术', '大学', '中学', '小学', '专业', '学科', '考研', '报考', '复习', '志愿', '指导', '入学', '课堂', '教材', '学习', '授课', '学生', '教师', '教育', '知识', '教学', '课程', '学习', '学生', '老师', '学校', '教育'],
            '健康': ['健康', '医疗', '医院', '医生', '病人', '疾病', '治疗', '药物', '疫苗', '预防', '保健', '养生', '饮食', '运动', '锻炼', '体检', '症状', '诊断', '手术', '康复', '身体', '心理', '精神', '健康', '医疗', '医院', '医生', '病人', '疾病', '治疗', '药物', '疫苗', '预防', '保健', '养生', '饮食', '运动', '锻炼', '体检', '症状', '诊断', '手术', '康复', '身体', '心理', '精神'],
            '生活': ['生活', '家庭', '父母', '孩子', '朋友', '同事', '邻居', '社区', '日常', '起居', '饮食', '睡眠', '工作', '休息', '购物', '消费', '习惯', '爱好', '时间', '安排', '计划', '目标', '事业', '感情', '婚恋', '生活', '家庭', '父母', '孩子', '朋友', '同事', '邻居', '社区', '日常', '起居', '饮食', '睡眠', '工作', '休息', '购物', '消费', '习惯', '爱好', '时间', '安排', '计划', '目标', '事业', '感情', '婚恋'],
            '娱乐': ['电影', '音乐', '明星', '演员', '歌手', '节目', '综艺', '电视剧', '小说', '漫画', '动画', '体育', '足球', '篮球', '游泳', '跑步', '健身', '旅游', '美食', '时尚', '潮流', '追剧', '听歌', '观影', '电影', '音乐', '明星', '演员', '歌手', '节目', '综艺', '电视剧', '小说', '漫画', '动画', '体育', '足球', '篮球', '游泳', '跑步', '健身', '旅游', '美食', '时尚', '潮流', '追剧', '听歌', '观影'],
            '游戏': ['游戏', '手游', '网游', '单机', '竞技', '电竞', 'PC游戏', '手机游戏', '主机游戏', '掌机', '游戏机', '玩家', '攻略', '技能', '装备', '升级', '打怪', '副本', '排位', '赛季', '充值', '道具', '游戏', '手游', '网游', '单机', '竞技', '电竞', 'PC游戏', '手机游戏', '主机游戏', '掌机', '游戏机', '玩家', '攻略', '技能', '装备', '升级', '打怪', '副本', '排位', '赛季', '充值', '道具']
        }
        
        # 停用词
        self.stop_words = {
            '的', '了', '是', '在', '有', '和', '与', '或', '但', '而', '等', '为', '以', '上', '下', '中', '后', '前', '个', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '这', '那', '他', '她', '它', '我', '你', '们', '可以', '能够', '应该', '需要', '必须', '不', '没', '无', '别', '要', '会', '能', '将', '就', '都', '也', '还', '又', '再', '已', '经', '正', '把', '被', '从', '向', '往', '到', '对', '给', '让', '使', '叫', '请', '变得', '比较', '非常', '很', '更', '最', '太', '够', '差不多', '几乎', '完全', '十分', '特别', '尤其', '主要', '重要', '关键', '核心', '基本', '地', '得', '着', '过', '来', '去', '出', '进', '回', '起', '开', '关', '收', '放', '拿', '送', '带', '留', '掉', '左', '右', '东', '西', '南', '北', '间', '里', '外', '内', '今', '昨', '明', '年', '月', '日', '时', '分', '秒', '周', '天', '小时', '分钟', '秒钟', '现在', '过去', '将来', '首先', '其次', '然后', '接着', '最后', '总之', '因此', '所以', '不过', '然而', '虽然', '即使', '如果', '要是', '假如', '除非', '只要', '无论', '不管', '尽管', '还是', '或者', '以及', '另外', '此外', '而且', '并且', '同时', '因为', '，', '。', '！', '？', '；', '：', '"', '"', ''', ''', '（', '）', '（', '）', '【', '】', '《', '》', '、', '…', '——', '-', '_', '+', '=', '*', '/', '\\', '|', '<', '>', '@', '#', '$', '%', '^', '&', '(', ')', '[', ']', '{', '}', '~', '`', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'
        }
    
    def tokenize(self, text):
        """分词和过滤"""
        text = text.replace('\\r', '\n').replace('\r', '\n')
        words = jieba.cut(text)
        return [word.strip() for word in words if len(word.strip()) >= 2 and word.strip() not in self.stop_words and not word.strip().isdigit()]
    
    def prepare_training_data(self):
        """准备训练数据"""
        training_data = {}
        
        for category, keywords in self.category_keywords.items():
            # 为每个类别生成多个训练文本
            texts = []
            
            # 基础文本：关键词组合
            base_text = ' '.join(keywords)
            texts.append(base_text)
            
            # 为每个关键词生成相关文本
            for keyword in keywords[:10]:  # 限制数量避免过多
                text_variations = self.generate_text_variations(category, keyword)
                texts.extend(text_variations)
            
            # 合并所有文本
            combined_text = ' '.join(texts)
            training_data[category] = combined_text
        
        return training_data
    
    def generate_text_variations(self, category, keyword):
        """为特定类别和关键词生成文本变体"""
        variations = {
            '教育': [
                f"学习{keyword}很重要",
                f"{keyword}是教育的重要内容",
                f"通过{keyword}提高知识水平",
                f"{keyword}在教学中发挥重要作用",
                f"学生应该掌握{keyword}"
            ],
            '健康': [
                f"{keyword}对健康有益",
                f"关注{keyword}保持身体健康",
                f"通过{keyword}预防疾病",
                f"医生建议注重{keyword}",
                f"合理的{keyword}很重要"
            ],
            '生活': [
                f"{keyword}是生活的一部分",
                f"在生活中{keyword}很常见",
                f"良好的{keyword}习惯很重要",
                f"家庭生活中需要{keyword}",
                f"{keyword}让生活更美好"
            ],
            '娱乐': [
                f"{keyword}很有趣",
                f"通过{keyword}获得娱乐",
                f"{keyword}是娱乐活动",
                f"观看{keyword}很享受",
                f"{keyword}带来快乐"
            ],
            '游戏': [
                f"{keyword}是游戏要素",
                f"在游戏中{keyword}很重要",
                f"玩家喜欢{keyword}",
                f"{keyword}提升游戏体验",
                f"游戏中的{keyword}系统"
            ]
        }
        
        return variations.get(category, [f"{keyword}相关内容"])
    
    def train(self, force_rebuild=False):
        """训练分类器"""
        model_file = "naive_bayes_model.pkl"
        
        # 如果模型存在且不强制重建，直接加载
        if not force_rebuild and os.path.exists(model_file):
            print("发现已存在的贝叶斯分类器模型，尝试加载...")
            if self.load_model(model_file):
                return True
        
        print("开始训练贝叶斯分类器...")
        
        # 准备训练数据
        training_data = self.prepare_training_data()
        
        # 初始化
        self.categories = {}
        self.word_counts = {}
        self.vocab = set()
        self.total_docs = 0
        
        # 对每个类别进行训练
        for category, text in training_data.items():
            # 分词
            words = self.tokenize(text)
            
            # 更新词汇表
            self.vocab.update(words)
            
            # 统计类别文档数
            self.categories[category] = 1  # 每个类别一个文档
            self.total_docs += 1
            
            # 统计词汇频次
            self.word_counts[category] = Counter(words)
        
        self.vocab_size = len(self.vocab)
        
        # 计算类别的对数概率
        for category in self.categories:
            # P(category) = count(category) / total_docs
            self.category_log_probs[category] = math.log(self.categories[category] / self.total_docs)
        
        # 计算词汇的对数概率（使用拉普拉斯平滑）
        alpha = 1.0  # 平滑参数
        for category in self.word_counts:
            self.word_log_probs[category] = {}
            total_words_in_category = sum(self.word_counts[category].values())
            
            for word in self.vocab:
                # P(word|category) = (count(word, category) + alpha) / (total_words_in_category + alpha * vocab_size)
                word_count = self.word_counts[category].get(word, 0)
                prob = (word_count + alpha) / (total_words_in_category + alpha * self.vocab_size)
                self.word_log_probs[category][word] = math.log(prob)
        
        # 保存模型
        self.save_model(model_file)
        print("贝叶斯分类器训练完成！")
        return True
    
    def predict(self, text):
        """预测文本类别"""
        if not self.category_log_probs:
            # 返回默认概率分布
            default_probs = {cat: 1.0/len(self.category_keywords) for cat in self.category_keywords}
            return "其他", default_probs
        
        words = self.tokenize(text)
        
        # 计算每个类别的分数
        scores = {}
        for category in self.category_log_probs:
            # 开始于类别的对数概率
            score = self.category_log_probs[category]
            
            # 添加每个词的对数概率
            for word in words:
                if word in self.word_log_probs[category]:
                    score += self.word_log_probs[category][word]
            
            scores[category] = score
        
        # 找到得分最高的类别
        if scores and len(scores) > 0:
            best_category = max(scores, key=scores.get)
            # 计算概率分布（归一化）
            max_score = max(scores.values())
            exp_scores = {cat: math.exp(score - max_score) for cat, score in scores.items()}
            total_exp_score = sum(exp_scores.values())
            probs = {cat: exp_score / total_exp_score for cat, exp_score in exp_scores.items()}
            
            return best_category, probs
        
        # 如果没有有效分数，返回默认概率分布
        default_probs = {cat: 1.0/len(self.category_keywords) for cat in self.category_keywords}
        return "其他", default_probs
    
    def save_model(self, filename):
        """保存模型"""
        model_data = {
            'categories': self.categories,
            'word_counts': self.word_counts,
            'vocab': self.vocab,
            'category_log_probs': self.category_log_probs,
            'word_log_probs': self.word_log_probs,
            'total_docs': self.total_docs,
            'vocab_size': self.vocab_size
        }
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filename):
        """加载模型"""
        try:
            with open(filename, 'rb') as f:
                model_data = pickle.load(f)
            
            self.categories = model_data['categories']
            self.word_counts = model_data['word_counts']
            self.vocab = model_data['vocab']
            self.category_log_probs = model_data['category_log_probs']
            self.word_log_probs = model_data['word_log_probs']
            self.total_docs = model_data['total_docs']
            self.vocab_size = model_data['vocab_size']
            
            print("贝叶斯分类器模型加载成功！")
            return True
        except Exception as e:
            print(f"加载模型失败: {e}")
            return False


def test_naive_bayes():
    """测试贝叶斯分类器"""
    print("=== 朴素贝叶斯分类器测试 ===\n")
    
    # 创建分类器
    classifier = NaiveBayesClassifier()
    
    # 训练模型
    classifier.train()
    
    # 测试文本
    test_texts = [
        "今天学习了机器学习的算法，老师讲得很详细",
        "我去看医生了，医生说我的身体很健康",
        "周末和家人一起吃饭，生活很幸福",
        "这部电影很精彩，音乐也很好听",
        "我在玩王者荣耀，这个游戏很有趣"
    ]
    
    expected_categories = ["教育", "健康", "生活", "娱乐", "游戏"]
    
    print("测试结果：")
    correct = 0
    for i, text in enumerate(test_texts):
        predicted, probs = classifier.predict(text)
        expected = expected_categories[i]
        
        print(f"文本: {text}")
        print(f"预测类别: {predicted} (期望: {expected})")
        print(f"概率分布: {probs}")
        print(f"正确: {'是' if predicted == expected else '否'}")
        print("-" * 50)
        
        if predicted == expected:
            correct += 1
    
    accuracy = correct / len(test_texts)
    print(f"准确率: {correct}/{len(test_texts)} = {accuracy:.2%}")
    
    return classifier


if __name__ == "__main__":
    test_naive_bayes()