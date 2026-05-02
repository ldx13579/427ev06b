import os
import sys
import yaml
import argparse
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_processing import DataProcessor
from src.train_eval import Trainer, PoolingComparison
from src.sentiment_classification import AspectSentimentPipeline
from src.sentiment_knowledge_base import SentimentKnowledgeBase, AdversarialSampleGenerator, DataAugmentor
from src.adversarial_training import AdversarialTrainer, MaskingStrategyComparator
from src.bert_crf_model import BertCrfSentimentClassifier, BertCrfForAspectExtraction
from src.knowledge_graph import KnowledgeGraph
from src.knowledge_enhanced_attention import KnowledgeEnhancedSentimentModel
from src.t5_generative_model import T5GenerativeModel, T5Trainer, ModelComparison, AspectSentimentDataset
from transformers import BertTokenizer, AutoConfig
from torch.utils.data import DataLoader


def load_config(config_path: str = 'config.yaml') -> Dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def run_training(config: Dict, pooling_strategy: str = 'mean', 
                 use_sample_data: bool = True) -> Dict:
    print(f"\n开始训练，池化策略: {pooling_strategy}")
    
    data_processor = DataProcessor(config)
    
    if use_sample_data:
        print("使用示例数据进行训练...")
        train_loader, val_loader, test_loader = data_processor.prepare_sample_data(num_samples=200)
    else:
        print("从文件加载数据...")
        train_loader, val_loader, test_loader = data_processor.prepare_data(
            train_path=config['data']['train_path'],
            val_path=config['data']['val_path'],
            test_path=config['data']['test_path']
        )
    
    trainer = Trainer(config, pooling_strategy=pooling_strategy)
    
    save_dir = os.path.join(config['output']['save_dir'], pooling_strategy)
    os.makedirs(save_dir, exist_ok=True)
    
    training_history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        save_dir=save_dir
    )
    
    test_loss, test_metrics, test_report = trainer.test(test_loader)
    
    print(f"\n测试结果:")
    print(f"测试损失: {test_loss:.4f}")
    print(f"测试指标: {test_metrics}")
    print(f"\n分类报告:\n{test_report}")
    
    plot_path = os.path.join(save_dir, 'training_history.png')
    trainer.plot_training_history(save_path=plot_path)
    
    return {
        'training_history': training_history,
        'test_metrics': test_metrics,
        'test_report': test_report,
        'trainer': trainer
    }


def run_pooling_comparison(config: Dict, use_sample_data: bool = True) -> Dict:
    print("\n开始池化策略对比实验...")
    print(f"对比策略: {config['pooling']['strategies']}")
    
    data_processor = DataProcessor(config)
    
    if use_sample_data:
        print("使用示例数据...")
        train_loader, val_loader, test_loader = data_processor.prepare_sample_data(num_samples=200)
    else:
        print("从文件加载数据...")
        train_loader, val_loader, test_loader = data_processor.prepare_data(
            train_path=config['data']['train_path'],
            val_path=config['data']['val_path'],
            test_path=config['data']['test_path']
        )
    
    comparison = PoolingComparison(config)
    
    save_dir = config['output']['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    
    results = comparison.run_comparison(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        save_dir=save_dir
    )
    
    print("\n" + "="*60)
    print("对比实验结果汇总:")
    print("="*60)
    
    for strategy, result in results.items():
        print(f"\n{strategy} 池化策略:")
        print(f"  准确率: {result['test_metrics'].get('accuracy', 0):.4f}")
        print(f"  精确率: {result['test_metrics'].get('precision', 0):.4f}")
        print(f"  召回率: {result['test_metrics'].get('recall', 0):.4f}")
        print(f"  F1分数: {result['test_metrics'].get('f1', 0):.4f}")
    
    return results


def run_inference(config: Dict, text: str, pooling_strategy: str = 'mean',
                  model_path: Optional[str] = None) -> Dict:
    print(f"\n对文本进行情感分析: {text}")
    
    pipeline = AspectSentimentPipeline(config, pooling_strategy=pooling_strategy)
    
    if model_path and os.path.exists(model_path):
        pipeline.load_models(sentiment_model_path=model_path)
    
    result = pipeline.analyze(text, extract_method='rule')
    
    print("\n分析结果:")
    print(f"文本: {result['text']}")
    print(f"抽取的属性词: {result['aspects']}")
    print(f"整体情感: {result['overall_sentiment']['label']}")
    
    if result['aspect_sentiments']:
        print("\n各属性情感:")
        for aspect, sentiment in result['aspect_sentiments'].items():
            print(f"  - {aspect}: {sentiment['label']}")
    
    return result


def run_batch_inference(config: Dict, texts: List[str], 
                        pooling_strategy: str = 'mean') -> List[Dict]:
    print(f"\n批量情感分析，共 {len(texts)} 条文本...")
    
    pipeline = AspectSentimentPipeline(config, pooling_strategy=pooling_strategy)
    
    results = pipeline.analyze_batch(texts, extract_method='rule')
    
    print("\n批量分析结果:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. 文本: {result['text']}")
        print(f"   属性词: {result['aspects']}")
        print(f"   整体情感: {result['overall_sentiment']['label']}")
        
        if result['aspect_sentiments']:
            print("   各属性情感:")
            for aspect, sentiment in result['aspect_sentiments'].items():
                print(f"      - {aspect}: {sentiment['label']}")
    
    return results


def run_adversarial_training(config: Dict, method: str = 'fgm',
                              use_sample_data: bool = True) -> Dict:
    print(f"\n开始对抗训练，方法: {method.upper()}")
    
    from src.bert_model import MultiAspectSentimentModel
    
    data_processor = DataProcessor(config)
    
    if use_sample_data:
        print("使用示例数据...")
        train_loader, val_loader, test_loader = data_processor.prepare_sample_data(num_samples=200)
    else:
        print("从文件加载数据...")
        train_loader, val_loader, test_loader = data_processor.prepare_data(
            train_path=config['data']['train_path'],
            val_path=config['data']['val_path'],
            test_path=config['data']['test_path']
        )
    
    model = MultiAspectSentimentModel(config, pooling_strategy='mean')
    kb = SentimentKnowledgeBase()
    
    adv_trainer = AdversarialTrainer(model, config, knowledge_base=kb)
    
    if method == 'fgm':
        results = adv_trainer.train_with_fgm(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=config['training']['epochs'],
            epsilon=1.0
        )
    elif method == 'pgd':
        results = adv_trainer.train_with_pgd(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=config['training']['epochs'],
            epsilon=1.0,
            alpha=0.3,
            steps=3
        )
    else:
        raise ValueError(f"不支持的对抗训练方法: {method}")
    
    print(f"\n{method.upper()} 对抗训练完成!")
    print(f"最佳验证准确率: {results['best_val_accuracy']:.4f}")
    
    print("\n训练历史:")
    print(f"  清洁样本损失: {results['training_history']['clean_loss']}")
    print(f"  对抗样本损失: {results['training_history']['adversarial_loss']}")
    
    return results


def run_masking_comparison(config: Dict, use_sample_data: bool = True) -> Dict:
    print("\n开始不同掩码策略的对比实验...")
    print(f"对比策略: aspect_only, sentiment_only, both, random, none")
    
    from src.bert_model import MultiAspectSentimentModel
    from transformers import BertTokenizer
    
    data_processor = DataProcessor(config)
    
    if use_sample_data:
        print("使用示例数据...")
        sample_texts = [
            "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。",
            "餐厅的环境很好，服务态度也很棒，不过菜品味道一般。",
            "这个笔记本电脑的性能很强劲，散热也不错，价格有点贵。",
            "酒店的房间很干净，床也很舒服，就是隔音效果不太好。",
            "这款衣服的面料很柔软，穿着也很舒适，就是款式有点旧。",
        ] * 20
        
        sample_aspects = [
            ["屏幕", "拍照效果", "电池续航"],
            ["环境", "服务态度", "菜品味道"],
            ["性能", "散热", "价格"],
            ["房间", "床", "隔音效果"],
            ["面料", "穿着", "款式"],
        ] * 20
        
        sample_sentiments = [
            [2, 2, 0],
            [2, 2, 1],
            [2, 2, 0],
            [2, 2, 0],
            [2, 2, 0],
        ] * 20
    else:
        print("从文件加载数据...")
        df = data_processor.load_data(config['data']['train_path'])
        sample_texts, sample_aspects, sample_sentiments = data_processor.process_dataframe(df)
    
    model = MultiAspectSentimentModel(config, pooling_strategy='mean')
    tokenizer = BertTokenizer.from_pretrained(config['model']['name'])
    kb = SentimentKnowledgeBase()
    
    comparator = MaskingStrategyComparator(model, config, tokenizer, knowledge_base=kb)
    
    results = comparator.evaluate_with_masking(sample_texts, sample_aspects, sample_sentiments)
    
    print("\n" + "="*60)
    print("掩码策略对比结果:")
    print("="*60)
    
    print(f"\n{'策略':<15}{'准确率':<12}{'F1分数':<12}{'样本数':<10}")
    print("-"*50)
    
    for strategy, result in results.items():
        print(f"{strategy:<15}"
              f"{result.get('accuracy', 0):.4f}      "
              f"{result.get('f1', 0):.4f}      "
              f"{result.get('num_samples', 0)}")
    
    if results:
        best_strategy = max(results.items(), key=lambda x: x[1].get('f1', 0))
        print(f"\n最佳策略 (按F1分数): {best_strategy[0]}")
        print(f"F1分数: {best_strategy[1].get('f1', 0):.4f}")
    
    print("\n" + "="*60)
    print("开始鲁棒性评估...")
    print("="*60)
    
    robustness_results = comparator.evaluate_robustness(
        sample_texts[:50], sample_aspects[:50], sample_sentiments[:50]
    )
    
    print(f"\n鲁棒性评估结果:")
    summary = robustness_results.get('summary', {})
    print(f"  原始准确率: {summary.get('original_accuracy', 0):.4f}")
    print(f"  情感翻转准确率: {summary.get('flipped_accuracy', 0):.4f}")
    print(f"  反事实准确率: {summary.get('counterfactual_accuracy', 0):.4f}")
    print(f"  掩码准确率: {summary.get('masked_accuracy', 0):.4f}")
    print(f"  综合鲁棒性分数: {summary.get('robustness_score', 0):.4f}")
    
    return {
        'masking_results': results,
        'robustness_results': robustness_results
    }


def run_adversarial_sample_demo(config: Dict) -> Dict:
    print("\n" + "="*60)
    print("对抗样本生成演示")
    print("="*60)
    
    kb = SentimentKnowledgeBase()
    generator = AdversarialSampleGenerator(kb)
    
    sample_texts = [
        "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。",
        "餐厅的环境很好，服务态度也很棒，不过菜品味道一般。",
        "这个笔记本电脑的性能很强劲，散热也不错，价格有点贵。",
    ]
    
    results = {}
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n{'='*50}")
        print(f"示例 {i}: {text}")
        print(f"{'='*50}")
        
        print("\n1. 情感词翻转:")
        flipped_text, flip_info = generator.flip_sentiment(text)
        print(f"   原文本: {text}")
        print(f"   翻转后: {flipped_text}")
        if flip_info['flipped']:
            print(f"   翻转的词: {flip_info.get('flipped_words', {})}")
        
        print("\n2. 掩码策略演示:")
        strategies = ['aspect_only', 'sentiment_only', 'both', 'random']
        for strategy in strategies:
            masked_text, mask_info = generator.mask_text(text, strategy)
            if mask_info['masked']:
                print(f"   {strategy}: {masked_text}")
                mask_details = mask_info.get('mask_details', [])
                if mask_details:
                    types = [m['type'] for m in mask_details]
                    print(f"      掩码类型: {types}")
        
        print("\n3. 反事实生成 (将'屏幕'的情感从正面翻转为负面):")
        cf_text, cf_info = generator.generate_counterfactual(text, '屏幕', 0)
        if cf_info['generated']:
            print(f"   原文本: {text}")
            print(f"   反事实: {cf_text}")
            modifications = cf_info.get('modifications', [])
            for mod in modifications:
                print(f"      修改: {mod['original']} -> {mod['replacement']}")
        else:
            print(f"   无法生成反事实: {cf_info.get('reason', '未知原因')}")
        
        results[text] = {
            'flipped': {'text': flipped_text, 'info': flip_info},
            'counterfactual': {'text': cf_text, 'info': cf_info}
        }
    
    return results


def run_knowledge_enhanced_training(config: Dict, use_sample_data: bool = True) -> Dict:
    print("\n" + "="*60)
    print("开始知识增强BERT模型训练")
    print("="*60)
    
    from src.bert_model import MultiAspectSentimentModel
    
    data_processor = DataProcessor(config)
    knowledge_graph = KnowledgeGraph()
    
    if use_sample_data:
        print("使用示例数据...")
        train_loader, val_loader, test_loader = data_processor.prepare_sample_data(num_samples=200)
    else:
        print("从文件加载数据...")
        train_loader, val_loader, test_loader = data_processor.prepare_data(
            train_path=config['data']['train_path'],
            val_path=config['data']['val_path'],
            test_path=config['data']['test_path']
        )
    
    print("\n初始化知识增强模型...")
    bert_config = AutoConfig.from_pretrained(config['model']['name'])
    model = KnowledgeEnhancedSentimentModel(
        bert_config,
        num_labels=config['model']['num_labels'],
        knowledge_graph=knowledge_graph
    )
    
    print("\n模型架构:")
    print(f"  知识增强层: 将WordNet-Affect和SenticNet知识注入注意力层")
    print(f"  知识注意力掩码: 引导模型聚焦属性词与情感词的语义关系")
    print(f"  知识门控机制: 动态融合原始特征和知识增强特征")
    
    from src.train_eval import Trainer
    trainer = Trainer(config, pooling_strategy='mean')
    trainer.model = model
    
    save_dir = os.path.join(config['output']['save_dir'], 'knowledge_enhanced')
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n开始训练...")
    training_history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        save_dir=save_dir
    )
    
    test_loss, test_metrics, test_report = trainer.test(test_loader)
    
    print("\n" + "="*60)
    print("知识增强模型测试结果:")
    print("="*60)
    print(f"测试损失: {test_loss:.4f}")
    print(f"准确率: {test_metrics.get('accuracy', 0):.4f}")
    print(f"精确率: {test_metrics.get('precision', 0):.4f}")
    print(f"召回率: {test_metrics.get('recall', 0):.4f}")
    print(f"F1分数: {test_metrics.get('f1', 0):.4f}")
    
    return {
        'training_history': training_history,
        'test_metrics': test_metrics,
        'test_report': test_report,
        'model': model
    }


def run_t5_training(config: Dict, use_sample_data: bool = True) -> Dict:
    print("\n" + "="*60)
    print("开始T5生成式模型训练")
    print("="*60)
    
    t5_config = config.get('t5', {})
    
    knowledge_graph = KnowledgeGraph()
    
    print("\n初始化T5模型...")
    
    model_path = t5_config.get('model_path')
    model_name = t5_config.get('model_name', 't5-small')
    
    if model_path and model_path != 'null':
        model_name_or_path = model_path
    else:
        model_name_or_path = model_name
    
    t5_model = T5GenerativeModel(
        model_name_or_path=model_name_or_path,
        model_config=t5_config,
        knowledge_graph=knowledge_graph
    )
    
    print(f"  使用模型路径: {t5_model.model_path_used}")
    
    print("\n模型架构:")
    print(f"  生成式框架: 将属性抽取和情感分类统一为文本生成任务")
    print(f"  输入格式: '分析情感: {{text}}'")
    print(f"  输出格式: '属性1:情感1 | 属性2:情感2 | ...'")
    print(f"  知识注入: 将WordNet-Affect和SenticNet知识注入编码器")
    print(f"  零样本支持: 可识别训练中未见的属性词")
    
    augment_config = t5_config.get('data_augmentation', {})
    enable_augmentation = augment_config.get('enable', True)
    synonym_replace_prob = augment_config.get('synonym_replace_prob', 0.2)
    augment_times = augment_config.get('augment_times', 2)
    
    if enable_augmentation:
        print(f"\n数据增强已启用:")
        print(f"  同义词替换概率: {synonym_replace_prob}")
        print(f"  每个样本增强次数: {augment_times}")
    
    print("\n准备数据集...")
    sample_texts = [
        "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。",
        "餐厅的环境很好，服务态度也很棒，不过菜品味道一般。",
        "这个笔记本电脑的性能很强劲，散热也不错，价格有点贵。",
        "酒店的房间很干净，床也很舒服，就是隔音效果不太好。",
        "这款衣服的面料很柔软，穿着也很舒适，就是款式有点旧。",
    ] * 40
    
    sample_aspect_sentiments = [
        {'aspects': ['屏幕', '拍照效果', '电池续航'], 'sentiments': [2, 2, 0]},
        {'aspects': ['环境', '服务态度', '菜品味道'], 'sentiments': [2, 2, 1]},
        {'aspects': ['性能', '散热', '价格'], 'sentiments': [2, 2, 0]},
        {'aspects': ['房间', '床', '隔音效果'], 'sentiments': [2, 2, 0]},
        {'aspects': ['面料', '穿着', '款式'], 'sentiments': [2, 2, 0]},
    ] * 40
    
    max_length = t5_config.get('max_length', 128)
    max_target_length = t5_config.get('max_target_length', 64)
    
    dataset = AspectSentimentDataset(
        texts=sample_texts,
        aspect_sentiments=sample_aspect_sentiments,
        tokenizer=t5_model.tokenizer,
        max_length=max_length,
        max_target_length=max_target_length,
        knowledge_graph=knowledge_graph,
        enable_augmentation=enable_augmentation,
        synonym_replace_prob=synonym_replace_prob,
        augment_times=augment_times
    )
    
    print(f"  数据集大小: {len(dataset)} 样本")
    if enable_augmentation:
        print(f"  原始数据量: {len(sample_texts)}, 增强后: {len(dataset)}")
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    from torch.utils.data import random_split
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    batch_size = t5_config.get('batch_size', 8)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    trainer = T5Trainer(t5_model, config)
    
    save_dir = os.path.join(config['output']['save_dir'], 't5_generative')
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n开始训练...")
    epochs = t5_config.get('epochs', 5)
    learning_rate = t5_config.get('learning_rate', 3e-5)
    
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        save_dir=save_dir
    )
    
    print("\n" + "="*60)
    print("T5生成式模型训练完成!")
    print("="*60)
    print(f"最佳验证损失: {results['best_val_loss']:.4f}")
    
    print("\n训练历史:")
    for history in results['training_history']:
        print(f"  Epoch {history['epoch']}: 训练损失={history['train_loss']:.4f}, 验证损失={history['val_loss']:.4f}")
    
    return {
        'training_results': results,
        'model': t5_model,
        'trainer': trainer
    }


def run_t5_inference(config: Dict, text: Optional[str] = None) -> Dict:
    print("\n" + "="*60)
    print("T5生成式模型推理演示")
    print("="*60)
    
    t5_config = config.get('t5', {})
    
    knowledge_graph = KnowledgeGraph()
    
    model_path = t5_config.get('model_path')
    model_name = t5_config.get('model_name', 't5-small')
    
    if model_path and model_path != 'null':
        model_name_or_path = model_path
    else:
        model_name_or_path = model_name
    
    t5_model = T5GenerativeModel(
        model_name_or_path=model_name_or_path,
        model_config=t5_config,
        knowledge_graph=knowledge_graph
    )
    
    print(f"  使用模型路径: {t5_model.model_path_used}")
    
    if text is None:
        text = "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。"
    
    print(f"\n输入文本: {text}")
    print(f"\n开始分析...")
    
    result = t5_model.analyze_text(text)
    
    print("\n" + "-"*60)
    print("分析结果:")
    print("-"*60)
    print(f"生成的文本: {result['generated_text']}")
    print(f"抽取的属性: {result['aspects']}")
    print(f"情感极性ID: {result['sentiments']}")
    print(f"情感极性标签: {result['sentiment_labels']}")
    
    print("\n" + "="*60)
    print("零样本学习演示")
    print("="*60)
    
    zero_shot_config = t5_config.get('zero_shot', {})
    max_candidates = zero_shot_config.get('max_candidates', 10)
    use_pseudo_log_likelihood = zero_shot_config.get('use_pseudo_log_likelihood', True)
    
    print(f"\n零样本配置:")
    print(f"  最大候选项数量: {max_candidates}")
    print(f"  使用伪对数似然: {use_pseudo_log_likelihood}")
    
    unseen_text = "这款新手机的触控很灵敏，音质也很好，就是GPS定位不太准。"
    print(f"\n输入文本 (包含未见属性): {unseen_text}")
    
    zero_shot_result = t5_model.zero_shot_analyze(
        unseen_text,
        candidate_aspects=['触控', '音质', 'GPS定位', '屏幕', '电池', '拍照', '性能'],
        max_candidates=max_candidates,
        use_pseudo_log_likelihood=use_pseudo_log_likelihood,
        score_threshold=0.3
    )
    
    print(f"\n零样本分析结果:")
    print(f"识别的属性: {zero_shot_result['aspects']}")
    print(f"情感极性: {zero_shot_result['sentiment_labels']}")
    
    print(f"\n候选属性分数:")
    for aspect, scores in zero_shot_result['candidate_scores'].items():
        print(f"  {aspect}: 分数={scores['score']:.4f}, 情感={scores['sentiment']}")
    
    return {
        'regular_analysis': result,
        'zero_shot_analysis': zero_shot_result
    }


def run_model_comparison(config: Dict, use_sample_data: bool = True) -> Dict:
    print("\n" + "="*60)
    print("模型对比实验: BERT vs T5")
    print("="*60)
    
    from src.bert_model import MultiAspectSentimentModel
    from transformers import BertTokenizer
    
    t5_config = config.get('t5', {})
    knowledge_graph = KnowledgeGraph()
    
    print("\n准备测试数据...")
    
    test_texts = [
        "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。",
        "餐厅的环境很好，服务态度也很棒，不过菜品味道一般。",
        "这个笔记本电脑的性能很强劲，散热也不错，价格有点贵。",
        "酒店的房间很干净，床也很舒服，就是隔音效果不太好。",
        "这款衣服的面料很柔软，穿着也很舒适，就是款式有点旧。",
    ] * 10
    
    test_aspects = [
        ["屏幕", "拍照效果", "电池续航"],
        ["环境", "服务态度", "菜品味道"],
        ["性能", "散热", "价格"],
        ["房间", "床", "隔音效果"],
        ["面料", "穿着", "款式"],
    ] * 10
    
    test_sentiments = [
        [2, 2, 0],
        [2, 2, 1],
        [2, 2, 0],
        [2, 2, 0],
        [2, 2, 0],
    ] * 10
    
    print("\n初始化模型...")
    bert_model = MultiAspectSentimentModel(config, pooling_strategy='mean')
    
    model_path = t5_config.get('model_path')
    model_name = t5_config.get('model_name', 't5-small')
    
    if model_path and model_path != 'null':
        model_name_or_path = model_path
    else:
        model_name_or_path = model_name
    
    t5_model = T5GenerativeModel(
        model_name_or_path=model_name_or_path,
        model_config=t5_config,
        knowledge_graph=knowledge_graph
    )
    
    print(f"  BERT模型: {config['model']['name']}")
    print(f"  T5模型: {t5_model.model_path_used}")
    
    tokenizer = BertTokenizer.from_pretrained(config['model']['name'])
    
    print("\n开始对比实验...")
    comparator = ModelComparison(config)
    
    batch_size = t5_config.get('batch_size', 8)
    
    comparison_results = comparator.compare_models(
        bert_model=bert_model,
        t5_model=t5_model,
        test_texts=test_texts,
        test_aspects=test_aspects,
        test_sentiments=test_sentiments,
        tokenizer=tokenizer,
        batch_size=batch_size
    )
    
    print("\n" + "="*60)
    print("对比实验报告:")
    print("="*60)
    print(comparison_results['report'])
    
    return comparison_results


def main():
    parser = argparse.ArgumentParser(description='基于BERT的方面级情感分析 (完整增强版)')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'compare', 'infer', 'batch_infer',
                                'adv_train', 'mask_compare', 'adv_demo',
                                'knowledge_train', 't5_train', 't5_infer',
                                'model_compare'],
                       help='运行模式: \n'
                            '  train: 训练单模型\n'
                            '  compare: 对比池化策略\n'
                            '  infer: 单文本推理\n'
                            '  batch_infer: 批量推理\n'
                            '  adv_train: 对抗训练 (FGM/PGD)\n'
                            '  mask_compare: 掩码策略对比\n'
                            '  adv_demo: 对抗样本生成演示\n'
                            '  knowledge_train: 知识增强BERT训练\n'
                            '  t5_train: T5生成式模型训练\n'
                            '  t5_infer: T5模型推理演示\n'
                            '  model_compare: BERT vs T5模型对比')
    parser.add_argument('--pooling', type=str, default='mean',
                       choices=['mean', 'max', 'attention'],
                       help='池化策略: mean(均值池化), max(最大值池化), attention(注意力池化)')
    parser.add_argument('--text', type=str, default=None, help='待分析的文本')
    parser.add_argument('--use_sample', action='store_true', default=True,
                       help='是否使用示例数据')
    parser.add_argument('--model_path', type=str, default=None, help='预训练模型路径')
    parser.add_argument('--adv_method', type=str, default='fgm',
                       choices=['fgm', 'pgd'],
                       help='对抗训练方法: fgm(快速梯度法), pgd(投影梯度下降)')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    for dir_name in [config['output']['save_dir'], config['output']['log_dir'], 
                     config['output']['result_dir']]:
        os.makedirs(dir_name, exist_ok=True)
    
    if args.mode == 'train':
        run_training(config, pooling_strategy=args.pooling, use_sample_data=args.use_sample)
    
    elif args.mode == 'compare':
        run_pooling_comparison(config, use_sample_data=args.use_sample)
    
    elif args.mode == 'infer':
        if args.text is None:
            default_text = "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。"
            print(f"未提供文本，使用示例文本: {default_text}")
            args.text = default_text
        
        run_inference(config, args.text, pooling_strategy=args.pooling, 
                      model_path=args.model_path)
    
    elif args.mode == 'batch_infer':
        sample_texts = [
            "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。",
            "餐厅的环境很好，服务态度也很棒，不过菜品味道一般。",
            "这个笔记本电脑的性能很强劲，散热也不错，价格有点贵。",
            "酒店的房间很干净，床也很舒服，就是隔音效果不太好。",
            "这款衣服的面料很柔软，穿着也很舒适，就是款式有点旧。",
        ]
        
        run_batch_inference(config, sample_texts, pooling_strategy=args.pooling)
    
    elif args.mode == 'adv_train':
        run_adversarial_training(config, method=args.adv_method, use_sample_data=args.use_sample)
    
    elif args.mode == 'mask_compare':
        run_masking_comparison(config, use_sample_data=args.use_sample)
    
    elif args.mode == 'adv_demo':
        run_adversarial_sample_demo(config)
    
    elif args.mode == 'knowledge_train':
        run_knowledge_enhanced_training(config, use_sample_data=args.use_sample)
    
    elif args.mode == 't5_train':
        run_t5_training(config, use_sample_data=args.use_sample)
    
    elif args.mode == 't5_infer':
        run_t5_inference(config, text=args.text)
    
    elif args.mode == 'model_compare':
        run_model_comparison(config, use_sample_data=args.use_sample)


if __name__ == '__main__':
    main()
