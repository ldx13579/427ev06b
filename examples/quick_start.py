import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from src.sentiment_classification import AspectSentimentPipeline
from src.data_processing import DataProcessor
from src.train_eval import Trainer, PoolingComparison


def load_config(config_path='config.yaml'):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def example_single_inference():
    print("\n" + "="*60)
    print("示例1: 单文本情感分析推理")
    print("="*60)
    
    config = load_config()
    
    pipeline = AspectSentimentPipeline(config, pooling_strategy='mean')
    
    texts = [
        "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。",
        "餐厅的环境很好，服务态度也很棒，不过菜品味道一般。",
        "这个笔记本电脑的性能很强劲，散热也不错，价格有点贵。",
    ]
    
    for text in texts:
        print(f"\n分析文本: {text}")
        result = pipeline.analyze(text, extract_method='rule')
        
        print(f"抽取的属性词: {result['aspects']}")
        print(f"整体情感: {result['overall_sentiment']['label']}")
        
        if result['aspect_sentiments']:
            print("各属性情感:")
            for aspect, sentiment in result['aspect_sentiments'].items():
                print(f"  - {aspect}: {sentiment['label']}")


def example_training():
    print("\n" + "="*60)
    print("示例2: 模型训练 (使用示例数据)")
    print("="*60)
    
    config = load_config()
    
    for dir_name in ['outputs', 'logs', 'results']:
        os.makedirs(dir_name, exist_ok=True)
    
    data_processor = DataProcessor(config)
    
    print("准备示例数据...")
    train_loader, val_loader, test_loader = data_processor.prepare_sample_data(num_samples=100)
    
    print(f"训练批次数量: {len(train_loader)}")
    print(f"验证批次数量: {len(val_loader)}")
    print(f"测试批次数量: {len(test_loader)}")
    
    print("\n开始训练 (使用均值池化)...")
    trainer = Trainer(config, pooling_strategy='mean')
    
    training_history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        save_dir='outputs/mean'
    )
    
    print(f"\n训练完成!")
    print(f"最佳验证准确率: {training_history['best_val_accuracy']:.4f}")
    
    print("\n进行测试...")
    test_loss, test_metrics, test_report = trainer.test(test_loader)
    
    print(f"\n测试结果:")
    print(f"测试损失: {test_loss:.4f}")
    print(f"测试准确率: {test_metrics['accuracy']:.4f}")
    print(f"测试F1分数: {test_metrics['f1']:.4f}")


def example_pooling_comparison():
    print("\n" + "="*60)
    print("示例3: 三种池化策略对比实验")
    print("="*60)
    
    config = load_config()
    
    for dir_name in ['outputs', 'logs', 'results']:
        os.makedirs(dir_name, exist_ok=True)
    
    data_processor = DataProcessor(config)
    
    print("准备示例数据...")
    train_loader, val_loader, test_loader = data_processor.prepare_sample_data(num_samples=150)
    
    print(f"\n对比策略: {config['pooling']['strategies']}")
    print("说明:")
    print("  - mean: 均值池化 - 对所有token的隐藏状态取平均值")
    print("  - max: 最大值池化 - 对所有token的隐藏状态取最大值")
    print("  - attention: 注意力池化 - 学习注意力权重，加权平均token隐藏状态")
    
    comparison = PoolingComparison(config)
    
    results = comparison.run_comparison(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        save_dir='outputs'
    )
    
    print("\n" + "="*60)
    print("对比实验结果汇总:")
    print("="*60)
    
    print(f"\n{'策略':<15}{'准确率':<12}{'精确率':<12}{'召回率':<12}{'F1分数':<12}")
    print("-"*63)
    
    for strategy, result in results.items():
        metrics = result['test_metrics']
        print(f"{strategy:<15}"
              f"{metrics.get('accuracy', 0):.4f}      "
              f"{metrics.get('precision', 0):.4f}      "
              f"{metrics.get('recall', 0):.4f}      "
              f"{metrics.get('f1', 0):.4f}")
    
    print("\n" + "="*60)
    print("策略分析:")
    print("="*60)
    print("1. 均值池化 (Mean Pooling):")
    print("   - 简单高效，计算速度快")
    print("   - 适合数据量较小的场景")
    print("   - 可能忽略重要的局部信息")
    
    print("\n2. 最大值池化 (Max Pooling):")
    print("   - 关注最突出的特征")
    print("   - 适合情感分类中捕捉关键词")
    print("   - 可能忽略整体语义信息")
    
    print("\n3. 注意力池化 (Attention Pooling):")
    print("   - 可学习的权重分配")
    print("   - 能够关注重要的token")
    print("   - 参数量较大，训练时间较长")
    print("   - 通常在数据充足时效果更好")


if __name__ == '__main__':
    print("\n" + "*"*60)
    print("基于BERT的方面级情感分析 - 快速开始示例")
    print("*"*60)
    
    print("\n请选择要运行的示例:")
    print("1. 单文本情感分析推理")
    print("2. 模型训练 (使用示例数据)")
    print("3. 三种池化策略对比实验")
    print("4. 运行全部示例")
    
    choice = input("\n请输入选择 (1-4): ").strip()
    
    if choice == '1':
        example_single_inference()
    elif choice == '2':
        example_training()
    elif choice == '3':
        example_pooling_comparison()
    elif choice == '4':
        example_single_inference()
        example_training()
        example_pooling_comparison()
    else:
        print("无效选择，运行默认示例: 单文本情感分析推理")
        example_single_inference()
    
    print("\n" + "*"*60)
    print("示例运行完成!")
    print("*"*60)
