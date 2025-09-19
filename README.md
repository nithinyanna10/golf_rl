# Franka Golf RL - Reinforcement Learning for Robotic Golf

A reinforcement learning project for training a Franka robotic arm to play golf using various PPO (Proximal Policy Optimization) algorithms and environment wrappers.

## 🏌️ Project Overview

This project implements a comprehensive reinforcement learning system for training a Franka robotic arm to perform golf-related tasks. The system includes multiple PPO variants, environment wrappers, and evaluation tools.

## 🚀 Features

- **Multiple PPO Implementations**: Various PPO agent configurations optimized for different golf scenarios
- **Environment Wrappers**: Custom wrappers for different golf task complexities
- **Training Scripts**: Comprehensive training pipeline with monitoring and visualization
- **Evaluation Tools**: Model testing and performance evaluation utilities
- **Dashboard**: Web-based monitoring and visualization interface

## 📁 Project Structure

```
franka_golf_rl/
├── src/
│   ├── agents/           # RL agent implementations
│   ├── environment/      # Environment wrappers and utilities
│   ├── evaluation/       # Model evaluation tools
│   ├── training/         # Training utilities
│   └── utils/           # General utilities
├── scripts/             # Training and testing scripts
├── experiments/         # Trained models and results
├── configs/            # Configuration files
├── dashboard/          # Web dashboard for monitoring
└── requirements.txt    # Python dependencies
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- MuJoCo physics engine
- PyTorch
- Stable Baselines3

### Setup
```bash
# Clone the repository
git clone https://github.com/nithinyanna10/golf_rl.git
cd golf_rl

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 🎯 Usage

### Training a Model
```bash
# Basic PPO training
python scripts/train_ppo_basic.py

# Improved PPO with custom wrapper
python scripts/train_improved_ppo.py

# Balanced PPO for smooth performance
python scripts/train_balanced_ppo.py

# Aggressive grasp PPO
python scripts/train_aggressive_grasp.py
```

### Testing a Model
```bash
# Test basic model
python scripts/test_model_simple.py

# Test improved grasp
python scripts/test_improved_grasp_simple.py

# Test aggressive grasp
python scripts/test_aggressive_grasp_simple.py
```

### Monitoring Training
```bash
# Visual monitoring during training
python scripts/visual_monitor.py

# Monitor training progress
python scripts/monitor_training.py
```

### Web Dashboard
```bash
# Start the web dashboard
cd dashboard
python app.py
```

## 🤖 Available Agents

### PPO Agents
- **Basic PPO**: Standard PPO implementation
- **Improved PPO**: Enhanced PPO with better hyperparameters
- **Balanced PPO**: Optimized for smooth, consistent performance
- **Aggressive PPO**: High-performance variant for aggressive grasping
- **Ultra Smooth PPO**: Maximum smoothness optimization

### Environment Wrappers
- **Simple Wrapper**: Basic environment setup
- **Improved Wrapper**: Enhanced observation and reward shaping
- **Smooth Wrapper**: Optimized for smooth motion
- **Balanced Wrapper**: Balanced performance and smoothness
- **Aggressive Wrapper**: High-performance aggressive behavior
- **Effective Wrapper**: Optimized for effectiveness

## 📊 Training Results

The project includes pre-trained models in the `experiments/` directory:

- `balanced_ppo_500k.zip`: Balanced PPO model trained for 500k steps
- `aggressive_grasp_ppo_500k.zip`: Aggressive grasp model
- `improved_grasp_ppo_500k.zip`: Improved grasp model
- `effective_ppo_step_100000.zip`: Effective PPO model

## 🔧 Configuration

### Environment Configuration
Modify environment parameters in the respective wrapper files:
- `src/environment/simple_wrapper.py`
- `src/environment/improved_wrapper.py`
- `src/environment/smooth_wrapper.py`

### Training Configuration
Adjust training parameters in the training scripts:
- Learning rate
- Batch size
- Number of training steps
- Evaluation frequency

## 📈 Monitoring and Visualization

### Training Monitoring
- Real-time training metrics
- Loss curves and reward progression
- Model performance visualization

### Web Dashboard
- Interactive model testing
- Performance metrics visualization
- Training progress tracking

## 🧪 Evaluation

### Performance Metrics
- Success rate
- Average reward
- Episode length
- Motion smoothness

### Testing Scripts
- `test_environment.py`: Basic environment testing
- `test_environment_extended.py`: Extended environment testing
- `test_agents.py`: Agent performance testing

## 📝 Experiment Logs

Training experiments are logged with:
- Training configuration
- Performance metrics
- Model checkpoints
- Visualization data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Franka Emika for the robotic arm platform
- OpenAI for the MuJoCo physics engine
- Stable Baselines3 for the RL algorithms
- The reinforcement learning community for inspiration and resources

## 📞 Support

If you have any questions or need help:
- Open an issue on GitHub
- Check the documentation in each module
- Review the example scripts

---

**Happy Golfing with Robots! 🤖⛳**# golf_rl
