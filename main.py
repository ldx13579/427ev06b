import os
import sys
import yaml
import argparse
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_processing import DataProcessor
from src.train_eval import Trainer, PoolingComparison
from src.sentiment_classification import AspectSentimentPipeline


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


def main():
    parser = argparse.ArgumentParser(description='基于BERT的方面级情感分析')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'compare', 'infer', 'batch_infer'],
                       help='运行模式: train(训练单模型), compare(对比池化策略), infer(单文本推理), batch_infer(批量推理)')
    parser.add_argument('--pooling', type=str, default='mean',
                       choices=['mean', 'max', 'attention'],
                       help='池化策略: mean(均值池化), max(最大值池化), attention(注意力池化)')
    parser.add_argument('--text', type=str, default=None, help='待分析的文本')
    parser.add_argument('--use_sample', action='store_true', default=True,
                       help='是否使用示例数据')
    parser.add_argument('--model_path', type=str, default=None, help='预训练模型路径')
    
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


if __name__ == '__main__':
    main()
