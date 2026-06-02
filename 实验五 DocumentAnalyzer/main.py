import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import os
import platform
import subprocess
import sys
import json
import csv
import jieba
import time
import re
from collections import Counter
import glob
from corpus_builder import CorpusBuilder
from naive_bayes_classifier import NaiveBayesClassifier

class DocumentAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("文档分析器")
        
        # 设置窗口状态为最大化（确保全屏）
        self.root.state('zoomed')
        
        # 当前选择的目录和文件
        self.current_dir = ""
        self.file_list = []
        self.current_file_index = 0
        self.current_file_content = ""
        self.current_file_title = ""  # 存储当前文件的标题
        self.analysis_result = {}
        
        # 初始化全局IDF词典
        self.corpus_builder = None
        self.idf_dict = {}
        self.global_vocab = set()
        self.stop_words = set()  # 默认停用词集合
        self._load_global_idf()
        
        # 初始化贝叶斯分类器
        self.naive_bayes = None
        self._load_naive_bayes_classifier()
        
        # 创建界面
        self.create_widgets()
        
        # 自动加载examples目录作为默认目录
        self.load_default_directory()
    
    def _load_global_idf(self):
        """加载全局IDF词典"""
        try:
            self.corpus_builder = CorpusBuilder()
            if self.corpus_builder.load_idf_dict():
                self.idf_dict = self.corpus_builder.idf_dict
                self.global_vocab = self.corpus_builder.vocab
                print(f"已加载全局IDF词典，包含 {len(self.idf_dict)} 个词")
            else:
                print("无法加载IDF词典，将使用本地计算")
                # 创建默认的停用词列表
                self.stop_words = {'的', '了', '是', '在', '有', '和', '与', '或', '但', '而', '等', '为', '以', '上', '下', '中', '后', '前', '个', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '这', '那', '他', '她', '它', '我', '你', '们', '可以', '能够', '应该', '需要', '必须', '不', '没', '无', '别', '要', '会', '能', '将', '就', '都', '也', '还', '又', '再', '已', '经', '正', '把', '被', '从', '向', '往', '到', '对', '给', '让', '使', '叫', '请', '变得', '比较', '非常', '很', '更', '最', '太', '够', '差不多', '几乎', '完全', '十分', '特别', '尤其', '主要', '重要', '关键', '核心', '基本', '地', '得', '着', '过', '来', '去', '出', '进', '回', '起', '开', '关', '收', '放', '拿', '送', '带', '留', '掉', '左', '右', '东', '西', '南', '北', '间', '里', '外', '内', '今', '昨', '明', '年', '月', '日', '时', '分', '秒', '周', '天', '小时', '分钟', '秒钟', '现在', '过去', '将来', '首先', '其次', '然后', '接着', '最后', '总之', '因此', '所以', '不过', '然而', '虽然', '即使', '如果', '要是', '假如', '除非', '只要', '无论', '不管', '尽管', '还是', '或者', '以及', '另外', '此外', '而且', '并且', '同时', '因为'}
        except Exception as e:
            print(f"加载IDF词典时出错: {e}")
            print("将使用本地计算方法")
            # 创建默认的停用词列表
            self.stop_words = {'的', '了', '是', '在', '有', '和', '与', '或', '但', '而', '等', '为', '以', '上', '下', '中', '后', '前', '个', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '这', '那', '他', '她', '它', '我', '你', '们', '可以', '能够', '应该', '需要', '必须', '不', '没', '无', '别', '要', '会', '能', '将', '就', '都', '也', '还', '又', '再', '已', '经', '正', '把', '被', '从', '向', '往', '到', '对', '给', '让', '使', '叫', '请', '变得', '比较', '非常', '很', '更', '最', '太', '够', '差不多', '几乎', '完全', '十分', '特别', '尤其', '主要', '重要', '关键', '核心', '基本', '地', '得', '着', '过', '来', '去', '出', '进', '回', '起', '开', '关', '收', '放', '拿', '送', '带', '留', '掉', '左', '右', '东', '西', '南', '北', '间', '里', '外', '内', '今', '昨', '明', '年', '月', '日', '时', '分', '秒', '周', '天', '小时', '分钟', '秒钟', '现在', '过去', '将来', '首先', '其次', '然后', '接着', '最后', '总之', '因此', '所以', '不过', '然而', '虽然', '即使', '如果', '要是', '假如', '除非', '只要', '无论', '不管', '尽管', '还是', '或者', '以及', '另外', '此外', '而且', '并且', '同时', '因为'}
            self.corpus_builder = None
    
    def ensure_result_folder(self, base_dir=None):
        """确保result文件夹存在"""
        # 如果没有指定目录，使用当前目录
        base_dir = base_dir or os.getcwd()
        result_dir = os.path.join(base_dir, "result")
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
        return result_dir
    
    def _load_naive_bayes_classifier(self):
        """加载贝叶斯分类器"""
        try:
            self.naive_bayes = NaiveBayesClassifier()
            if self.naive_bayes.load_model("naive_bayes_model.pkl"):
                print("贝叶斯分类器模型加载成功")
            else:
                print("贝叶斯分类器模型不存在，开始训练...")
                self.naive_bayes.train()
        except Exception as e:
            print(f"加载贝叶斯分类器时出错: {e}")
            self.naive_bayes = None
    
    def create_widgets(self):
        """创建主界面组件"""
        # 创建主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧框架
        left_frame = ttk.LabelFrame(main_frame, text="文件管理", width=300)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_frame.pack_propagate(False)
        
        # 右侧框架
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 左侧界面
        self.create_left_panel(left_frame)
        
        # 右侧界面
        self.create_right_panel(right_frame)
    
    def create_left_panel(self, parent):
        """创建左侧面板"""
        # 选择目录按钮
        select_dir_frame = ttk.Frame(parent)
        select_dir_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(select_dir_frame, text="选择当前目录", 
                  command=self.select_directory).pack(fill=tk.X)
        
        # 当前目录显示
        self.dir_label = ttk.Label(parent, text="未选择目录", wraplength=280)
        self.dir_label.pack(pady=(0, 10))
        
        # 文件列表
        ttk.Label(parent, text="文件列表:").pack(anchor=tk.W, pady=(0, 5))
        
        # 创建Treeview显示文件列表
        tree_frame = ttk.Frame(parent)
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.file_tree = ttk.Treeview(tree_frame, show='tree')
        file_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.file_tree.yview)
        self.file_tree.configure(yscrollcommand=file_scrollbar.set)
        
        self.file_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        file_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.file_tree.bind('<Double-1>', self.on_file_select)
        
        # 开始分析按钮
        ttk.Button(parent, text="开始分析", command=self.start_analysis).pack(fill=tk.X, pady=(10, 0))
        
        # 批量分析按钮
        ttk.Button(parent, text="批量分析", command=self.batch_analysis).pack(fill=tk.X, pady=(5, 0))
    
    def create_right_panel(self, parent):
        """创建右侧面板"""
        # 文件内容显示区域
        content_frame = ttk.LabelFrame(parent, text="文件内容")
        content_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.content_text = scrolledtext.ScrolledText(content_frame, wrap=tk.WORD, height=15)
        self.content_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 分析结果显示区域
        analysis_frame = ttk.LabelFrame(parent, text="分析结果")
        analysis_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # 创建分析结果的各个输入框
        self.create_analysis_inputs(analysis_frame)
        
        # 底部导航按钮
        nav_frame = ttk.Frame(parent)
        nav_frame.pack(fill=tk.X)
        
        ttk.Button(nav_frame, text="上一文件", command=self.previous_file).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(nav_frame, text="下一页文件", command=self.next_file).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(nav_frame, text="显示结果", command=self.display_results).pack(side=tk.RIGHT)
    
    def create_analysis_inputs(self, parent):
        """创建分析结果的输入框"""
        # 题目
        ttk.Label(parent, text="题目:").grid(row=0, column=0, sticky=tk.W, padx=(5, 5), pady=2)
        self.title_entry = ttk.Entry(parent, width=50)
        self.title_entry.grid(row=0, column=1, sticky=tk.EW, padx=(0, 5), pady=2)
        
        # 类别
        ttk.Label(parent, text="类别:").grid(row=1, column=0, sticky=tk.W, padx=(5, 5), pady=2)
        self.category_entry = ttk.Entry(parent, width=50)
        self.category_entry.grid(row=1, column=1, sticky=tk.EW, padx=(0, 5), pady=2)
        
        # 关键词
        ttk.Label(parent, text="关键词:").grid(row=2, column=0, sticky=tk.W, padx=(5, 5), pady=2)
        self.keywords_entry = ttk.Entry(parent, width=50)
        self.keywords_entry.grid(row=2, column=1, sticky=tk.EW, padx=(0, 5), pady=2)
        
        # 实体
        ttk.Label(parent, text="实体:").grid(row=3, column=0, sticky=tk.W, padx=(5, 5), pady=2)
        self.entities_entry = ttk.Entry(parent, width=50)
        self.entities_entry.grid(row=3, column=1, sticky=tk.EW, padx=(0, 5), pady=2)
        
        # 摘要
        ttk.Label(parent, text="摘要:").grid(row=4, column=0, sticky=tk.W, padx=(5, 5), pady=2)
        self.abstract_text = scrolledtext.ScrolledText(parent, height=6, width=50)
        self.abstract_text.grid(row=4, column=1, sticky=tk.EW, padx=(0, 5), pady=2)
        
        # 分析进度
        ttk.Label(parent, text="分析进度:").grid(row=5, column=0, sticky=tk.W, padx=(5, 5), pady=2)
        self.progress_text = scrolledtext.ScrolledText(parent, height=16, width=80)
        self.progress_text.grid(row=5, column=1, columnspan=3, sticky=tk.EW, padx=(0, 5), pady=2)
        
        # 配置网格权重
        parent.columnconfigure(1, weight=1)
    
    def select_directory(self):
        """选择目录"""
        self.current_dir = filedialog.askdirectory()
        if self.current_dir:
            self.dir_label.config(text=f"当前目录: {os.path.basename(self.current_dir)}")
            self.load_file_list()
    
    def load_default_directory(self):
        """自动加载examples目录作为默认目录"""
        examples_dir = "examples"
        if os.path.exists(examples_dir):
            self.current_dir = examples_dir
            self.dir_label.config(text=f"当前目录: {os.path.basename(self.current_dir)}")
            self.load_file_list()
            print(f"已自动加载默认目录: {examples_dir}")
        else:
            print(f"默认目录 {examples_dir} 不存在")
    
    def load_file_list(self):
        """加载文件列表"""
        print(f"开始加载文件列表，目录: {self.current_dir}")  # 调试信息
        # 清空现有项目
        for item in self.file_tree.get_children():
            self.file_tree.delete(item)
        
        if not self.current_dir:
            print("没有选择目录")  # 调试信息
            return
        
        # 支持的文件类型
        supported_exts = ['*.txt', '*.md', '*.py', '*.java', '*.c', '*.cpp', '*.h', '*.js', '*.html', '*.css', '*.jsonl']
        
        self.file_list = []
        for ext in supported_exts:
            pattern = os.path.join(self.current_dir, ext)
            files = glob.glob(pattern)
            print(f"匹配 {ext}: 找到 {len(files)} 个文件")  # 调试信息
            self.file_list.extend(files)
        
        # 按文件名排序
        self.file_list.sort()
        print(f"总共找到 {len(self.file_list)} 个文件")  # 调试信息
        
        # 添加到树形控件
        for file_path in self.file_list:
            filename = os.path.basename(file_path)
            self.file_tree.insert('', tk.END, text=filename, values=(file_path,))
        
        self.current_file_index = 0
        print("文件列表加载完成")  # 调试信息
    
    def on_file_select(self, event):
        """文件双击选择事件"""
        print("文件选择事件触发")  # 调试信息
        selection = self.file_tree.selection()
        print(f"选择的项: {selection}")  # 调试信息
        if selection:
            item = self.file_tree.item(selection[0])
            file_path = item['values'][0]
            print(f"文件路径: {file_path}")  # 调试信息
            self.load_file_content(file_path)
    
    def load_file_content(self, file_path):
        """加载文件内容"""
        print(f"开始加载文件: {file_path}")  # 调试信息
        try:
            # 获取文件在列表中的索引
            if file_path in self.file_list:
                self.current_file_index = self.file_list.index(file_path)
            
            # 读取文件内容
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                if file_path.endswith('.jsonl'):
                    # JSONL文件特殊处理：提取title和content
                    lines = f.readlines()
                    print(f"JSONL文件行数: {len(lines)}")  # 调试信息
                    
                    # 提取JSON数据
                    title = ""
                    content = ""
                    for i, line in enumerate(lines, 1):
                        line = line.strip().replace('\\r', '\\n')  # 将\r转换为\n，保留换行
                        if line:
                            try:
                                import json
                                json_obj = json.loads(line)
                                # 提取title和content
                                if 'title' in json_obj:
                                    title = json_obj['title']
                                if 'content' in json_obj:
                                    content = json_obj['content'].replace('\\r', '\\n')  # 将\r转换为\n，保留换行
                                break  # 只处理第一条记录
                            except json.JSONDecodeError:
                                print(f"JSON解析错误在第{i}行: {line[:50]}...")  # 调试信息
                                continue
                    
                    # 设置文件内容
                    self.current_file_content = content
                    
                    # 存储并设置标题
                    self.current_file_title = title  # 存储标题到变量中
                    if title:
                        self.title_entry.delete(0, tk.END)
                        self.title_entry.insert(0, title)
                    
                    print(f"提取的标题: {title[:50]}..." if title else "未找到标题")  # 调试信息
                    print(f"提取的内容长度: {len(content)}")  # 调试信息
                    
                else:
                    self.current_file_content = f.read()
                    self.current_file_title = ""  # 非jsonl文件没有title字段
            
            # 显示文件内容
            print("开始显示文件内容到界面")  # 调试信息
            self.content_text.delete(1.0, tk.END)
            self.content_text.insert(1.0, self.current_file_content)
            print("文件内容显示完成")  # 调试信息
            
            # 进行NLP分析（无论是JSONL还是其他文件）
            self.perform_nlp_analysis()
            
        except Exception as e:
            print(f"加载文件时发生错误: {e}")  # 调试信息
            messagebox.showerror("错误", f"无法读取文件: {str(e)}")
    
    def clear_analysis_results(self):
        """清空分析结果"""
        # 只清空分析结果，保留当前文件的标题
        self.category_entry.delete(0, tk.END)
        self.keywords_entry.delete(0, tk.END)
        self.entities_entry.delete(0, tk.END)
        self.abstract_text.delete(1.0, tk.END)
        self.analysis_result = {}
    
    def start_analysis(self):
        """开始分析当前选择的文件"""
        selection = self.file_tree.selection()
        if not selection:
            messagebox.showwarning("警告", "请先选择要分析的文件")
            return
        
        item = self.file_tree.item(selection[0])
        file_path = item['values'][0]
        self.load_file_content(file_path)
    
    def perform_nlp_analysis(self):
        """自然语言处理分析功能"""
        if not self.current_file_content:
            return
        
        # 分析文本
        content = self.current_file_content
        
        # 1. 题目提取 - 对于jsonl文件直接使用存储的title，其他文件尝试从内容中提取
        if self.current_file_title:
            title = self.current_file_title  # 使用存储的标题（来自jsonl文件）
        else:
            title = self.extract_title(content)  # 其他文件尝试从内容中提取
        
        # 2. 关键词提取 - 使用jieba分词和词频统计
        keywords = self.extract_keywords(content)
        
        # 3. 类别分类 - 基于关键词的简单分类
        category = self.classify_category(content, keywords)
        
        # 4. 命名实体识别 - 识别人名、地名等
        entities = self.extract_entities(content)
        
        # 5. 摘要生成 - 提取关键句子
        abstract = self.generate_abstract(content)
        
        # 更新界面
        self.title_entry.delete(0, tk.END)
        self.title_entry.insert(0, title)
        
        self.category_entry.delete(0, tk.END)
        self.category_entry.insert(0, category)
        
        self.keywords_entry.delete(0, tk.END)
        self.keywords_entry.insert(0, keywords)
        
        self.entities_entry.delete(0, tk.END)
        self.entities_entry.insert(0, entities)
        
        self.abstract_text.delete(1.0, tk.END)
        self.abstract_text.insert(1.0, abstract)
        
        # 保存分析结果
        self.analysis_result = {
            'file_path': self.file_list[self.current_file_index] if self.current_file_index < len(self.file_list) else '',
            'title': title,
            'category': category,
            'keywords': keywords,
            'entities': entities,
            'abstract': abstract,
            'content': content
        }
    
    def extract_title(self, content):
        """提取标题方法 - 尝试从文本开头找到合适的标题"""
        lines = content.split('\n')
        for line in lines[:5]:  # 检查前5行
            line = line.strip()
            if line and len(line) < 100:  # 标题通常较短
                # 移除常见的标题标记
                title = re.sub(r'^#+\s*', '', line)
                title = re.sub(r'^[（\(][^）\)]*[）\)]\s*', '', title)
                if title and not title.startswith('import') and not title.startswith('//'):
                    return title
        return os.path.basename(self.file_list[self.current_file_index]) if self.current_file_index < len(self.file_list) else "未知标题"
    
    def extract_keywords(self, content):
        """关键词提取方法 - 使用全局TF-IDF算法和Jieba分词"""
        # 预处理内容
        content = content.replace('\\r', '\n').replace('\r', '\n')
        
        # 使用jieba进行中文分词
        words = jieba.cut(content)
        filtered_words = []
        for word in words:
            word = word.strip()
            # 使用更宽松的过滤条件
            stop_words = self.corpus_builder.stop_words if self.corpus_builder else self.stop_words
            if len(word) >= 1 and word not in stop_words and not word.isdigit():
                filtered_words.append(word)
        
        if not filtered_words:
            return ""
        
        # 计算词频
        word_freq = Counter(filtered_words)
        total_words = len(filtered_words)
        
        # 计算TF-IDF分数
        tfidf_scores = {}
        
        for word, freq in word_freq.items():
            # 计算TF (词频)
            tf = freq / total_words
            
            # 获取IDF值（使用全局IDF词典或默认值）
            if self.idf_dict and word in self.idf_dict:
                idf = self.idf_dict[word]
            else:
                # 如果不在IDF词典中，使用一个较小的默认值
                idf = 1.5
            
            # 计算TF-IDF
            tfidf = tf * idf
            tfidf_scores[word] = tfidf
        
        # 更智能的关键词排序算法
        def calculate_keyword_priority(word_score):
            word, tfidf_score = word_score
            
            # 1. 长度权重 - 优先选择多字词
            length_weight = 0.5 if len(word) > 1 else 0.1
            # 对于特别长的词汇给予额外奖励
            if len(word) >= 4:
                length_weight += 0.3
            
            # 2. 位置权重 - 出现在文档前部的词更重要
            position = content.find(word)
            if position >= 0:
                relative_position = position / len(content)
                if relative_position < 0.1:
                    position_weight = 0.4  # 开头10%
                elif relative_position < 0.3:
                    position_weight = 0.2  # 前30%
                elif relative_position < 0.5:
                    position_weight = 0.1  # 前50%
                else:
                    position_weight = 0
            else:
                position_weight = 0
            
            # 3. 词频权重 - 适度出现的词比过高频词更重要
            word_count = word_freq[word]
            total_words_in_doc = sum(word_freq.values())
            relative_freq = word_count / total_words_in_doc
            
            if 0.01 <= relative_freq <= 0.1:  # 适中出现频率最佳
                freq_weight = 0.3
            elif relative_freq > 0.1:  # 过高频降权
                freq_weight = -0.2
            else:  # 过低频
                freq_weight = 0.1
            
            # 4. 专业术语识别
            tech_words = ['人工智能', '机器学习', '深度学习', '神经网络', '自然语言处理', '计算机视觉', '算法', '数据', '模型', '训练', '预测', '分析', '处理', '技术', '系统', '方法', '应用', '实现', '开发', '研究']
            if word in tech_words or any(tech_word in word for tech_word in tech_words):
                tech_weight = 0.4
            else:
                tech_weight = 0
            
            # 5. IDF权重 - 低IDF值的词（常见词）降权
            idf_value = self.idf_dict.get(word, 1.0)
            if idf_value > 3.0:  # 低频专业词汇
                idf_weight = 0.2
            elif idf_value < 1.5:  # 高频普通词汇降权
                idf_weight = -0.1
            else:
                idf_weight = 0
            
            # 综合权重计算
            final_score = tfidf_score + length_weight + position_weight + freq_weight + tech_weight + idf_weight
            
            return final_score
        
        # 获取候选关键词
        candidates = list(tfidf_scores.items())
        
        # 按综合权重排序
        candidates.sort(key=calculate_keyword_priority, reverse=True)
        
        # 过滤并选择最终关键词
        final_keywords = []
        used_words = set()  # 避免重复
        
        for word, score in candidates:
            # 过滤条件：排除太短的无意义词汇
            if len(word) >= 2 or (word in self.global_vocab and len(word) >= 3):
                # 避免包含已选词汇的词汇（如避免同时选择"机器"和"机器学习"）
                is_duplicate = False
                for used_word in used_words:
                    if word in used_word or used_word in word:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    final_keywords.append(word)
                    used_words.add(word)
                    
                    if len(final_keywords) >= 10:
                        break
        
        return ','.join(final_keywords)
    
    def _simple_tfidf(self, filtered_words):
        """简化版TF-IDF，用于文档段落较少的情况"""
        if not filtered_words:
            return ""
        
        # 使用词频和位置权重
        word_freq = Counter(filtered_words)
        
        # 给出现在位置较前的词更高权重
        position_weight = {}
        for i, word in enumerate(filtered_words):
            if word not in position_weight:
                position_weight[word] = 0
            # 越早出现的词权重越高
            position_weight[word] += 1.0 / (i + 1)
        
        # 合并词频和位置权重
        weighted_scores = {}
        for word in filtered_words:
            # TF分数
            tf_score = word_freq[word] / len(filtered_words)
            # 位置权重分数
            position_score = position_weight[word] / len(filtered_words)
            # 综合分数
            weighted_scores[word] = tf_score + 0.3 * position_score
        
        # 获取前10个关键词
        top_keywords = sorted(weighted_scores.items(), key=lambda x: x[1], reverse=True)[:10]
        keywords = ','.join([word for word, score in top_keywords])
        
        return keywords
    
    def classify_category(self, content, keywords):
        """类别分类方法 - 使用贝叶斯分类器进行文本分类"""
        if self.naive_bayes is None:
            print("贝叶斯分类器未初始化，使用简单关键词分类")
            return self._simple_keyword_classification(content, keywords)
        
        try:
            # 使用贝叶斯分类器进行预测
            predicted_category, probabilities = self.naive_bayes.predict(content)
            
            # 如果置信度太低，使用简单的关键词分类作为备选
            max_prob = max(probabilities.values()) if probabilities else 0
            if max_prob < 0.3:  # 置信度阈值
                print(f"贝叶斯分类置信度较低 ({max_prob:.3f})，使用关键词分类作为备选")
                return self._simple_keyword_classification(content, keywords)
            
            return predicted_category
            
        except Exception as e:
            print(f"贝叶斯分类出错: {e}，使用关键词分类作为备选")
            return self._simple_keyword_classification(content, keywords)
    
    def _simple_keyword_classification(self, content, keywords):
        """简单的关键词分类方法（作为贝叶斯分类的备选）"""
        # 定义五个分类的关键词
        categories = {
            '教育': ['学习', '课程', '教学', '学生', '老师', '学校', '教育', '知识', '技能', '培训', '练习', '考试', '作业', '论文', '研究', '学术', '大学', '中学', '小学', '专业', '学科', '考研', '报考', '复习', '志愿', '指导', '入学'],
            '健康': ['健康', '医疗', '医院', '医生', '病人', '疾病', '治疗', '药物', '疫苗', '预防', '保健', '养生', '饮食', '运动', '锻炼', '体检', '症状', '诊断', '手术', '康复', '身体', '心理', '精神'],
            '生活': ['生活', '家庭', '父母', '孩子', '朋友', '同事', '邻居', '社区', '日常', '起居', '饮食', '睡眠', '工作', '休息', '购物', '消费', '习惯', '爱好', '时间', '安排', '计划', '目标', '事业', '感情', '婚恋'],
            '娱乐': ['电影', '音乐', '明星', '演员', '歌手', '节目', '综艺', '电视剧', '小说', '漫画', '动画', '体育', '足球', '篮球', '游泳', '跑步', '健身', '旅游', '美食', '时尚', '潮流', '追剧', '听歌', '观影'],
            '游戏': ['游戏', '手游', '网游', '单机', '竞技', '电竞', 'PC游戏', '手机游戏', '主机游戏', '掌机', '游戏机', '玩家', '攻略', '技能', '装备', '升级', '打怪', '副本', '排位', '赛季', '充值', '道具']
        }
        
        content_lower = content.lower()
        keyword_list = keywords.split(',') if keywords else []
        
        scores = {}
        for category, category_keywords in categories.items():
            score = 0
            for keyword in keyword_list:
                for cat_keyword in category_keywords:
                    if cat_keyword in keyword or cat_keyword in content_lower:
                        score += 1
            scores[category] = score
        
        # 返回得分最高的分类
        if scores:
            best_category = max(scores, key=scores.get)
            if scores[best_category] > 0:
                return best_category
        
        # 如果没有匹配到任何类别，返回"其他"
        return "其他"
    
    def extract_entities(self, content):
        """命名实体识别方法 - 使用jieba分词结合规则识别人名、地名、组织名等"""
        try:
            # 使用jieba进行分词
            words = jieba.cut(content)
            
            entities = []
            
            # 人名识别 - 基于jieba分词结果和中文姓名模式
            # jieba会识别常见的中文人名
            for word in words:
                # 人名识别：2-4个字符，且符合中文姓名模式
                if 2 <= len(word) <= 4:
                    # 常见姓氏
                    common_surnames = ['张', '李', '王', '赵', '刘', '陈', '杨', '黄', '周', '吴', '徐', '孙', '胡', '朱', '高', '林', '何', '郭', '马', '罗', '梁', '宋', '郑', '谢', '韩', '唐', '冯', '于', '董', '萧', '程', '曹', '袁', '邓', '许', '傅', '沈', '曾', '彭', '吕', '苏', '卢', '蒋', '蔡', '贾', '丁', '魏', '薛', '叶', '阎', '余', '潘', '杜', '戴', '夏', '锺', '汪', '田', '任', '姜', '范', '方', '石', '姚', '谭', '廖', '邹', '熊', '金', '陆', '郝', '孔', '白', '崔', '康', '毛', '邱', '秦', '江', '史', '顾', '侯', '邵', '孟', '龙', '万', '段', '漕', '钱', '汤', '尹', '黎', '易', '常', '武', '乔', '贺', '赖', '龚', '文']
                    if word[0] in common_surnames:
                        # 检查名字部分是否合理
                        name_part = word[1:]
                        if all('一' <= char <= '鿿' for char in name_part):
                            entities.append((word, 'PER'))
            
            # 地名识别 - 常见城市和省份
            locations = ['北京', '上海', '广州', '深圳', '杭州', '南京', '苏州', '武汉', '成都', '重庆', '西安', '天津', '青岛', '大连', '厦门', '宁波', '济南', '郑州', '长沙', '昆明', '哈尔滨', '长春', '沈阳', '石家庄', '太原', '呼和浩特', '银川', '西宁', '乌鲁木齐', '拉萨', '兰州', '贵阳', '海口', '南宁', '福州', '南昌', '合肥', '无锡', '常州', '温州', '嘉兴', '金华', '台州', '绍兴', '徐州', '唐山', '秦皇岛', '珠海', '中山', '江门', '惠州', '汕头', '湛江', '洛阳', '开封', '包头', '大庆', '鞍山', '抚顺', '吉林市', '齐齐哈尔', '桂林', '北海', '三亚', '宜春', '赣州', '上饶', '九江', '景德镇']
            for location in locations:
                if location in content:
                    entities.append((location, 'LOC'))
            
            # 组织名识别 - 包含公司、学校等关键词的短语
            org_pattern = r'[^，。！？；：\s]{2,20}(?:公司|大学|学院|学校|中学|小学|幼儿园|医院|卫生|政府|部门|局|厅|处|研究所|研究院|实验室|中心|基金会|协会|联盟|委员会|出版社|报社|电视台|网站|平台|工厂|制造厂|加工厂)'
            organizations = re.findall(org_pattern, content)
            for org in organizations:
                entities.append((org, 'ORG'))
            
            if not entities:
                return ""
            
            # 合并所有实体并限制数量
            unique_entities = list(dict.fromkeys([entity for entity, etype in entities]))  # 保持顺序的去重
            
            return ','.join(unique_entities[:10])  # 限制数量
            
        except Exception as e:
            print(f"jieba实体识别出错: {e}，使用备用识别方法")
            return self._backup_extract_entities(content)
    
    def _backup_extract_entities(self, content):
        """备用命名实体识别方法"""
        entities = []
        
        # 人名识别 - 简单的中文姓名模式
        person_pattern = r'[张李王赵刘陈杨黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏锺汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段漕钱汤尹黎易常武乔贺赖龚文][伟芳华敏静丽强磊军涛玲艳娟梅芳莉莎娟董璇琳颖倩雪莲莲瑞]{1,2}'
        persons = re.findall(person_pattern, content)
        entities.extend(persons)
        
        # 地名识别 - 常见城市和省份
        locations = ['北京', '上海', '广州', '深圳', '杭州', '南京', '苏州', '武汉', '成都', '重庆', '西安', '天津', '青岛', '大连', '厦门', '宁波', '济南', '郑州', '长沙', '昆明', '哈尔滨', '长春', '沈阳', '石家庄', '太原', '呼和浩特', '银川', '西宁', '乌鲁木齐', '拉萨', '兰州', '贵阳', '海口', '南宁', '福州', '南昌', '合肥', '无锡', '常州', '温州', '嘉兴', '金华', '台州', '绍兴', '徐州', '唐山', '秦皇岛', '珠海', '中山', '江门', '惠州', '汕头', '湛江', '洛阳', '开封', '包头', '大庆', '鞍山', '抚顺', '吉林市', '齐齐哈尔', '桂林', '北海', '三亚', '宜春', '赣州', '上饶', '九江', '景德镇']
        for location in locations:
            if location in content:
                entities.append(location)
        
        # 组织名识别 - 包含公司、学校等关键词的短语
        org_pattern = r'[^，。！？；：\s]{2,20}(?:公司|大学|学院|学校|中学|小学|幼儿园|医院|卫生|政府|部门|局|厅|处|研究所|研究院|实验室|中心|基金会|协会|联盟|委员会|出版社|报社|电视台|网站|平台|工厂|制造厂|加工厂)'
        organizations = re.findall(org_pattern, content)
        entities.extend(organizations)
        
        # 去重并返回
        unique_entities = list(set(entities))
        return ','.join(unique_entities[:10])  # 限制数量
    
    def generate_abstract(self, content):
        """摘要生成方法 - 基于TextRank算法的句子重要性分析，支持列表格式"""
        # 智能句子分割
        sentences = self._smart_sentence_split(content)
        
        if not sentences or len(sentences) < 2:
            return ""
        
        # 如果句子太少，回退到简单方法
        if len(sentences) < 3:
            return '。'.join(sentences[:2])
        
        try:
            # 构建句子相似度图
            similarity_graph = self._build_similarity_graph(sentences)
            
            # 使用TextRank算法计算句子重要性
            sentence_scores = self._textrank(similarity_graph, max_iter=100, tol=1e-4)
            
            # 选择重要性最高的句子
            top_indices = sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:min(3, len(sentences))]
            
            # 按原文顺序排列
            top_indices.sort()
            
            # 生成摘要
            abstract_sentences = [sentences[i] for i in top_indices]
            abstract = '。'.join(abstract_sentences)
            
            return abstract
            
        except Exception as e:
            print(f"TextRank算法出错: {e}，回退到简单方法")
            return self._simple_abstract(content)
    
    def _smart_sentence_split(self, content):
        """智能句子分割，支持多种格式包括序号格式"""
        content = content.strip()
        
        # 首先尝试按正常句子分隔符分割
        sentences = re.split(r'[。！？.!?]', content)
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) >= 10]
        
        # 如果正常分割得到的句子太少或太短，可能是特殊格式
        if len(sentences) < 2:
            # 1. 尝试按数字序号分割（如：1、2、3、...）
            if re.search(r'\d+[、.]', content):
                # 匹配数字+顿号或数字+句号的模式
                numbered_sentences = re.split(r'\d+[、.]', content)
                sentences = [s.strip() for s in numbered_sentences if s.strip() and len(s.strip()) >= 8]
            
            # 2. 尝试按中文括号序号分割（如：（一）（二）（三）...）
            elif re.search(r'[（(][一二三四五六七八九十\d]+[）)]', content):
                # 匹配中文括号+数字的模式
                bracket_sentences = re.split(r'[（(][一二三四五六七八九十\d]+[）)]', content)
                sentences = [s.strip() for s in bracket_sentences if s.strip() and len(s.strip()) >= 8]
            
            # 3. 尝试按顿号分割（列表格式）
            elif '、' in content:
                danhao_sentences = content.split('、')
                sentences = []
                for sentence in danhao_sentences:
                    sentence = sentence.strip()
                    if sentence and len(sentence) >= 8:  # 降低最小长度要求
                        # 如果句子包含括号且没有句号，添加句号
                        if ('（' in sentence or '(' in sentence) and not sentence.endswith('。'):
                            sentence += '。'
                        sentences.append(sentence)
            
            # 4. 尝试按逗号分割
            elif '，' in content and len(sentences) < 2:
                comma_sentences = content.split('，')
                sentences = []
                for sentence in comma_sentences:
                    sentence = sentence.strip()
                    if sentence and len(sentence) >= 8:
                        if not sentence.endswith('。'):
                            sentence += '。'
                        sentences.append(sentence)
        
        return sentences
    
    def _build_similarity_graph(self, sentences):
        """构建句子相似度图"""
        similarity_graph = {}
        
        # 初始化图结构
        for i in range(len(sentences)):
            similarity_graph[i] = {}
        
        # 计算句子对之间的相似度
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                similarity = self._calculate_sentence_similarity(sentences[i], sentences[j])
                
                # 只连接相似度高于阈值的句子
                if similarity > 0.1:  # 相似度阈值
                    similarity_graph[i][j] = similarity
                    similarity_graph[j][i] = similarity
        
        return similarity_graph
    
    def _calculate_sentence_similarity(self, sent1, sent2):
        """计算两个句子的相似度"""
        # 使用jieba分词
        words1 = set(jieba.cut(sent1.strip()))
        words2 = set(jieba.cut(sent2.strip()))
        
        # 过滤停用词和短词
        stop_words = self.corpus_builder.stop_words if self.corpus_builder else self.stop_words
        words1 = {w for w in words1 if len(w) >= 2 and w not in stop_words and not w.isdigit()}
        words2 = {w for w in words2 if len(w) >= 2 and w not in stop_words and not w.isdigit()}
        
        if not words1 or not words2:
            return 0.0
        
        # 计算Jaccard相似度
        intersection = words1 & words2
        union = words1 | words2
        
        jaccard_similarity = len(intersection) / len(union) if union else 0.0
        
        # 额外计算词汇重叠度
        overlap_ratio = len(intersection) / max(len(words1), len(words2))
        
        # 综合相似度 (Jaccard + 重叠度)
        final_similarity = 0.7 * jaccard_similarity + 0.3 * overlap_ratio
        
        return final_similarity
    
    def _textrank(self, graph, max_iter=100, tol=1e-4, d=0.85):
        """使用TextRank算法计算节点重要性"""
        # 初始化
        N = len(graph)
        if N == 0:
            return {}
        
        # 每个节点的初始权重
        scores = {i: 1.0 for i in range(N)}
        
        # 迭代计算
        for iteration in range(max_iter):
            new_scores = {}
            max_diff = 0
            
            for node in range(N):
                # 计算其他节点传递来的权重
                rank_sum = 0.0
                neighbors = graph[node]
                
                if neighbors:
                    for neighbor, weight in neighbors.items():
                        if weight > 0:
                            # 归一化权重
                            neighbor_sum = sum(graph[neighbor].values())
                            if neighbor_sum > 0:
                                rank_sum += weight * scores[neighbor] / neighbor_sum
                
                # PageRank公式
                new_score = (1 - d) + d * rank_sum
                new_scores[node] = new_score
                
                # 计算差值
                max_diff = max(max_diff, abs(new_score - scores[node]))
            
            scores = new_scores
            
            # 检查收敛
            if max_diff < tol:
                print(f"TextRank算法在第 {iteration + 1} 次迭代后收敛")
                break
        
        return scores
    
    def _simple_abstract(self, content):
        """简单的摘要方法（备用方案）"""
        # 使用智能句子分割
        sentences = self._smart_sentence_split(content)
        
        if not sentences:
            return ""
        
        # 计算句子得分（基于词频）
        words = jieba.cut(' '.join(sentences))
        word_freq = Counter(words)
        
        sentence_scores = []
        for i, sentence in enumerate(sentences):
            sentence_words = jieba.cut(sentence)
            score = sum(word_freq.get(word, 0) for word in sentence_words if len(word) >= 2)
            sentence_scores.append((score, i, sentence))
        
        # 按得分排序，选择前3个句子作为摘要
        sentence_scores.sort(reverse=True)
        top_sentences = sentence_scores[:min(3, len(sentences))]
        top_sentences.sort(key=lambda x: x[1])  # 按原文顺序排序
        
        # 清理重复句号
        abstract_sentences = []
        for sentence in [sentence for score, i, sentence in top_sentences]:
            # 清理句子末尾的句号，避免重复
            cleaned_sentence = sentence.rstrip('。')
            if cleaned_sentence and cleaned_sentence not in abstract_sentences:
                abstract_sentences.append(cleaned_sentence)
        
        abstract = '。'.join(abstract_sentences) + ('。' if abstract_sentences else '')
        return abstract
    
    def previous_file(self):
        """上一文件"""
        if self.current_file_index > 0:
            self.current_file_index -= 1
            file_path = self.file_list[self.current_file_index]
            self.load_file_content(file_path)
            
            # 选中新文件
            for item in self.file_tree.get_children():
                if self.file_tree.item(item)['values'][0] == file_path:
                    self.file_tree.selection_set(item)
                    break
    
    def next_file(self):
        """下一页文件"""
        if self.current_file_index < len(self.file_list) - 1:
            self.current_file_index += 1
            file_path = self.file_list[self.current_file_index]
            self.load_file_content(file_path)
            
            # 选中新文件
            for item in self.file_tree.get_children():
                if self.file_tree.item(item)['values'][0] == file_path:
                    self.file_tree.selection_set(item)
                    break
    
    def display_results(self):
        """显示结果文件内容"""
        # 构建结果文件路径
        result_path = os.path.join(self.current_dir if self.current_dir else "examples", "result", "result_log.csv")
        
        # 如果当前目录不存在，则使用examples目录
        if not os.path.exists(result_path):
            # 检查examples目录
            examples_dir = "examples"
            if os.path.exists(examples_dir):
                result_path = os.path.join(examples_dir, "result", "result_log.csv")
            else:
                messagebox.showwarning("警告", "找不到结果文件，请先进行批量分析")
                return
        
        if not os.path.exists(result_path):
            messagebox.showwarning("警告", f"结果文件不存在: {result_path}")
            return
        
        try:
            # 读取CSV文件内容
            with open(result_path, 'r', encoding='utf-8-sig') as f:
                content = f.read()
            
            # 在文件内容区域显示CSV内容
            self.content_text.delete(1.0, tk.END)
            self.content_text.insert(1.0, content)
            
            # 更新分析结果显示区域，显示文件信息
            self.title_entry.delete(0, tk.END)
            self.title_entry.insert(0, f"批量分析结果 - {os.path.basename(result_path)}")
            
            self.category_entry.delete(0, tk.END)
            self.category_entry.insert(0, "CSV格式结果文件")
            
            self.keywords_entry.delete(0, tk.END)
            self.keywords_entry.insert(0, "包含所有批量分析结果")
            
            self.entities_entry.delete(0, tk.END)
            self.entities_entry.insert(0, f"文件路径: {result_path}")
            
            self.abstract_text.delete(1.0, tk.END)
            self.abstract_text.insert(1.0, f"这是批量分析的结果文件。\n文件位置: {result_path}\n文件大小: {os.path.getsize(result_path)} 字节")
            
            messagebox.showinfo("成功", f"已显示结果文件内容:\n{result_path}")
            
        except Exception as e:
            messagebox.showerror("错误", f"读取结果文件时发生错误:\n{str(e)}")
    
    def save_result_to_jsonl(self, D_Mark, FileName, Title, KeyWord_HFWord, ClassLabel, NamedEntity, Abstract, Content, result_dir=None):
        """保存分析结果到JSONL文件"""
        timestamp = time.time()
        one_result = {
            "TimeStamp": str(timestamp),
            "D_Mark": D_Mark,
            "FileName": FileName,
            "Title": Title,
            "KeyWord_HFWord": KeyWord_HFWord,
            "ClassLabel": ClassLabel,
            "NamedEntity": NamedEntity,
            "Abstract": Abstract,
            "Content": Content
        }
        
        # 如果没有指定目录，使用当前目录
        if result_dir is None:
            result_dir = self.ensure_result_folder()
        else:
            result_dir = self.ensure_result_folder(result_dir)
        
        result_path = os.path.join(result_dir, "result_log.jsonl")
        try:
            with open(result_path, "a", encoding='utf-8') as f:
                result_string = json.dumps(one_result, ensure_ascii=False) + "\n"
                f.writelines(result_string)
        except Exception as e:
            messagebox.showerror("保存错误", f"保存文件时发生错误: {str(e)}")
    
    def batch_analysis(self):
        """批量分析当前目录中的所有JSONL文件"""
        if not self.current_dir:
            messagebox.showwarning("警告", "请先选择目录")
            return
        
        # 获取目录中的所有JSONL文件
        jsonl_files = []
        pattern = os.path.join(self.current_dir, "*.jsonl")
        jsonl_files = glob.glob(pattern)
        
        if not jsonl_files:
            messagebox.showwarning("警告", "当前目录中没有找到JSONL文件")
            return
        
        # 按文件名排序
        jsonl_files.sort()
        
        # 确认对话框
        result = messagebox.askyesno("确认", f"将对 {len(jsonl_files)} 个JSONL文件进行批量分析，是否继续？")
        if not result:
            return
        
        # 清空进度显示
        self.progress_text.delete(1.0, tk.END)
        self.progress_text.insert(1.0, f"开始批量分析...\n找到 {len(jsonl_files)} 个JSONL文件\n")
        self.progress_text.see(tk.END)  # 自动滚动到底部
        
        # 创建结果CSV文件路径（使用相对路径 examples/result/result_log.csv）
        # 获取当前工作目录
        cwd = os.getcwd()
        result_dir = os.path.join(cwd, "examples", "result")
        
        # 确保examples/result目录存在
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
            
        csv_path = os.path.join(result_dir, "result_log.csv")
        
        # 准备CSV文件头部
        headers = ["TimeStamp", "D_Mark", "FileName", "Title", "KeyWord_HFWord", "ClassLabel", "NamedEntity", "Abstract", "Document"]
        
        # 分析进度
        total_files = len(jsonl_files)
        processed_files = 0
        failed_files = []
        total_records = 0  # 累计总记录数
        
        try:
            # 打开CSV文件进行写入
            with open(csv_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=headers)
                writer.writeheader()
                
                # 更新进度显示
                self.progress_text.insert(tk.END, f"创建CSV文件: {csv_path}\n开始处理文件...\n")
                self.progress_text.see(tk.END)  # 自动滚动到底部
                self.root.update()  # 强制更新界面
                
                for jsonl_file in jsonl_files:
                    try:
                        filename = os.path.basename(jsonl_file)
                        self.progress_text.insert(tk.END, f"正在分析文件: {filename}\n")
                        self.progress_text.see(tk.END)  # 自动滚动到底部
                        self.root.update()
                        
                        print(f"正在分析文件: {filename}")
                        
                        # 读取JSONL文件内容
                        with open(jsonl_file, 'r', encoding='utf-8', errors='ignore') as f:
                            lines = f.readlines()
                        
                        # 处理JSONL文件中的每一行
                        line_count = 0
                        for line_num, line in enumerate(lines, 1):
                            line = line.strip().replace('\r', '\n')
                            if not line:
                                continue
                            
                            try:
                                # 解析JSON行
                                json_obj = json.loads(line)
                                
                                # 提取内容
                                title = json_obj.get('title', '')
                                content = json_obj.get('content', '').replace('\r', '\n')
                                
                                if not content:
                                    continue
                                
                                line_count += 1
                                
                                # 执行NLP分析
                                # 1. 关键词提取
                                keywords = self.extract_keywords(content)
                                
                                # 2. 类别分类
                                category = self.classify_category(content, keywords)
                                
                                # 3. 命名实体识别
                                entities = self.extract_entities(content)
                                
                                # 4. 摘要生成
                                abstract = self.generate_abstract(content)
                                
                                # 准备CSV行数据
                                timestamp = time.time()
                                csv_row = {
                                    "TimeStamp": str(timestamp),
                                    "D_Mark": "A",  # 完全自动分析结果
                                    "FileName": filename,
                                    "Title": title,
                                    "KeyWord_HFWord": keywords,
                                    "ClassLabel": category,
                                    "NamedEntity": entities,
                                    "Abstract": abstract,
                                    "Document": content
                                }
                                
                                # 写入CSV文件
                                writer.writerow(csv_row)
                                
                                # 更新进度显示（每10行更新一次，避免界面卡顿）
                                if line_count % 10 == 0 or line_count == 1:
                                    progress_msg = f"  已处理记录: {line_count} 条（累计: {total_records + line_count} 条）\n"
                                    self.progress_text.insert(tk.END, progress_msg)
                                    self.progress_text.see(tk.END)  # 自动滚动到底部
                                    self.root.update()
                                
                            except json.JSONDecodeError as e:
                                error_msg = f"  JSON解析错误在第 {line_num} 行: {str(e)}\n"
                                self.progress_text.insert(tk.END, error_msg)
                                self.progress_text.see(tk.END)  # 自动滚动到底部
                                print(f"JSON解析错误在文件 {filename} 第 {line_num} 行: {str(e)}")
                                continue
                        
                        processed_files += 1
                        total_records += line_count  # 累计总记录数
                        completion_msg = f"  ✅ 完成! 当前文件处理 {line_count} 条记录（累计: {total_records} 条）\n\n"
                        self.progress_text.insert(tk.END, completion_msg)
                        self.progress_text.see(tk.END)  # 自动滚动到底部
                        self.root.update()
                        
                        print(f"已处理 {processed_files}/{total_files} 个文件，累计 {total_records} 条记录")
                        
                    except Exception as e:
                        error_msg = f"  ❌ 处理文件 {filename} 时发生错误: {str(e)}\n\n"
                        self.progress_text.insert(tk.END, error_msg)
                        self.progress_text.see(tk.END)  # 自动滚动到底部
                        failed_files.append(filename)
                        print(f"处理文件 {filename} 时发生错误: {str(e)}")
                        continue
            
            # 显示最终结果
            self.progress_text.insert(tk.END, f"🎉 批量分析完成!\n")
            self.progress_text.insert(tk.END, f"成功处理: {processed_files}/{total_files} 个文件\n")
            self.progress_text.insert(tk.END, f"总计处理: {total_records} 条记录\n")
            self.progress_text.insert(tk.END, f"结果保存到: {csv_path}\n")
            if failed_files:
                self.progress_text.insert(tk.END, f"失败的文件: {', '.join(failed_files)}\n")
            self.progress_text.see(tk.END)  # 自动滚动到底部
            
            self.root.update()
            
            # 显示完成对话框
            success_msg = f"批量分析完成！\n成功处理: {processed_files}/{total_files} 个文件\n总计处理: {total_records} 条记录\n结果保存到: {csv_path}"
            if failed_files:
                success_msg += f"\n失败的文件: {', '.join(failed_files)}"
            
            messagebox.showinfo("完成", success_msg)
            
        except Exception as e:
            error_msg = f"❌ 批量分析过程中发生错误: {str(e)}\n"
            self.progress_text.insert(tk.END, error_msg)
            self.root.update()
            messagebox.showerror("错误", f"批量分析过程中发生错误: {str(e)}")

def main():
    root = tk.Tk()
    app = DocumentAnalyzer(root)
    root.mainloop()

if __name__ == "__main__":
    main()