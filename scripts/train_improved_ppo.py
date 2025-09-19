#!/usr/bin/env python3
"""
Improved PPO Training Script for Franka Golf RL
Uses enhanced wrapper and improved PPO agent for better learning
"""

import argparse
import sys
import os
from pathlib import Path
import time
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from sai_rl import SAIClient
from agents.ppo_improved import ImprovedPPOAgent
from environment.simple_improved_wrapper import SimpleImprovedWrapper

def train_improved_ppo(
    total_timesteps: int = 50000,
    learning_rate: float = 1e-4,
    n_steps: int = 1024,
    batch_size: int = 32,
    n_epochs: int = 4,
    save_path: str = "experiments/ppo_improved",
    render_interval: int = 1000,
    delay: float = 0.1
):
    """Train improved PPO agent with enhanced wrapper"""
    
    print("🚀 Starting Improved PPO Training with Enhanced Wrapper")
    print("=" * 60)
    
    # Create environment with improved wrapper
    print("🏌️ Creating environment with improved wrapper...")
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode="human", hide_overlay=False)
    
    # Wrap with simple improved wrapper
    env = SimpleImprovedWrapper(base_env)
    print(f"✅ Environment wrapped. Observation space: {env.observation_space.shape}")
    
    # Create improved PPO agent
    print("🤖 Creating improved PPO agent...")
    agent = ImprovedPPOAgent(
        action_space=env.action_space,
        observation_space=env.observation_space,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs
    )
    
    # Create model
    agent.create_model(env)
    
    # Training loop with periodic rendering
    print(f"🎯 Starting training for {total_timesteps} timesteps...")
    print(f"📺 Will render environment every {render_interval} steps")
    print("⏸️ Press Ctrl+C to stop training")
    print("=" * 60)
    
    try:
        # Train the agent
        agent.train(total_timesteps=total_timesteps, save_path=save_path)
        
        print("✅ Training completed!")
        print(f"💾 Model saved to {save_path}")
        
        # Print final statistics
        info = agent.get_info()
        wrapper_info = env.get_info()
        
        print("\n📊 Final Training Statistics:")
        print(f"   Total Episodes: {wrapper_info['episode_count']}")
        print(f"   Total Steps: {wrapper_info['total_steps']}")
        print(f"   Success Rate: {wrapper_info['success_count'] / max(1, wrapper_info['episode_count']):.2%}")
        print(f"   Grasp Rate: {wrapper_info['grasp_count'] / max(1, wrapper_info['episode_count']):.2%}")
        print(f"   Hit Rate: {wrapper_info['hit_count'] / max(1, wrapper_info['episode_count']):.2%}")
        print(f"   Best Reward: {wrapper_info['best_reward']:.2f}")
        # Note: Simple wrapper doesn't have curriculum stage
        print(f"   Best Reward: {wrapper_info['best_reward']:.2f}")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        if agent.is_trained:
            agent.save(save_path)
            print(f"💾 Model saved to {save_path}")
    
    finally:
        # Cleanup
        print("🧹 Cleanup completed")

def test_improved_model(
    model_path: str,
    test_episodes: int = 5,
    render: bool = True
):
    """Test the trained improved PPO model"""
    
    print(f"🧪 Testing Improved PPO Model from {model_path}")
    print("=" * 50)
    
    # Create environment
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode="human" if render else None, hide_overlay=False)
    env = SimpleImprovedWrapper(base_env)
    
    # Create and load agent
    agent = ImprovedPPOAgent(
        action_space=env.action_space,
        observation_space=env.observation_space
    )
    agent.load(model_path, env)
    
    # Test episodes
    total_rewards = []
    success_count = 0
    grasp_count = 0
    hit_count = 0
    
    for episode in range(test_episodes):
        print(f"\n🎮 Episode {episode + 1}/{test_episodes}")
        
        obs, info = env.reset()
        episode_reward = 0
        step_count = 0
        
        while True:
            # Get action from trained model
            action = agent.act(obs, deterministic=True)
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step_count += 1
            
            # Check for success
            if info.get('success', False):
                success_count += 1
            
            # Check for grasp (use original observation, not enhanced)
            original_obs = obs[:31]  # Take first 31 dimensions (original observation)
            if env.parser.is_grasped(original_obs):
                grasp_count += 1
            
            # Check for hit
            if info.get('ball_hit', False):
                hit_count += 1
            
            # Episode end
            if terminated or truncated:
                break
        
        total_rewards.append(episode_reward)
        print(f"   Reward: {episode_reward:.2f}, Steps: {step_count}")
        
        # Pause between episodes
        time.sleep(1.0)
    
    # Print test results
    print(f"\n📊 Test Results ({test_episodes} episodes):")
    print(f"   Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"   Success Rate: {success_count / test_episodes:.2%}")
    print(f"   Grasp Rate: {grasp_count / test_episodes:.2%}")
    print(f"   Hit Rate: {hit_count / test_episodes:.2%}")
    print(f"   Best Episode Reward: {np.max(total_rewards):.2f}")

def main():
    parser = argparse.ArgumentParser(description="Train or test improved PPO agent")
    parser.add_argument("--mode", choices=["train", "test"], default="train",
                       help="Mode: train or test")
    parser.add_argument("--timesteps", type=int, default=50000,
                       help="Total timesteps for training")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--n_steps", type=int, default=1024,
                       help="Number of steps per update")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size")
    parser.add_argument("--n_epochs", type=int, default=4,
                       help="Number of epochs per update")
    parser.add_argument("--save_path", type=str, default="experiments/ppo_improved",
                       help="Path to save/load model")
    parser.add_argument("--test", type=str, default=None,
                       help="Path to model for testing")
    parser.add_argument("--test_episodes", type=int, default=5,
                       help="Number of test episodes")
    parser.add_argument("--no_render", action="store_true",
                       help="Disable rendering during testing")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_improved_ppo(
            total_timesteps=args.timesteps,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            save_path=args.save_path
        )
    elif args.mode == "test":
        model_path = args.test or args.save_path
        test_improved_model(
            model_path=model_path,
            test_episodes=args.test_episodes,
            render=not args.no_render
        )

if __name__ == "__main__":
    main()
