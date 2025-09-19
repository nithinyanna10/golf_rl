#!/usr/bin/env python3
"""
Aggressive PPO Training Script for Franka Golf RL
Designed for fast, smooth execution like the best submissions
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
from agents.aggressive_ppo_agent import AggressivePPOAgent
from environment.aggressive_wrapper import AggressiveFrankaGolfWrapper

def train_aggressive_ppo(
    total_timesteps: int = 100000,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    save_path: str = "experiments/aggressive_ppo",
    render_interval: int = 1000,
    delay: float = 0.1
):
    """Train aggressive PPO agent with enhanced wrapper"""
    
    print("⚡ Starting Aggressive PPO Training for Fast Execution")
    print("=" * 60)
    
    # Create environment with aggressive wrapper
    print("🏌️ Creating environment with aggressive wrapper...")
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode="human", hide_overlay=False)
    
    # Wrap with aggressive wrapper
    env = AggressiveFrankaGolfWrapper(base_env)
    print(f"✅ Environment wrapped. Observation space: {env.observation_space.shape}")
    
    # Create aggressive PPO agent
    print("🤖 Creating aggressive PPO agent...")
    agent = AggressivePPOAgent(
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
        print(f"   Fast Success Rate: {wrapper_info['fast_success_count'] / max(1, wrapper_info['success_count']):.2%}")
        print(f"   Best Reward: {wrapper_info['best_reward']:.2f}")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        if agent.is_trained:
            agent.save(save_path)
            print(f"💾 Model saved to {save_path}")
    
    finally:
        # Cleanup
        print("🧹 Cleanup completed")

def test_aggressive_model(
    model_path: str,
    test_episodes: int = 5,
    render: bool = True
):
    """Test the trained aggressive PPO model"""
    
    print(f"🧪 Testing Aggressive PPO Model from {model_path}")
    print("=" * 50)
    
    # Create environment
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode="human" if render else None, hide_overlay=False)
    env = AggressiveFrankaGolfWrapper(base_env)
    
    # Create and load agent
    agent = AggressivePPOAgent(
        action_space=env.action_space,
        observation_space=env.observation_space
    )
    agent.load(model_path, env)
    
    # Test episodes
    total_rewards = []
    success_count = 0
    grasp_count = 0
    hit_count = 0
    fast_success_count = 0
    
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
                if step_count < 50:
                    fast_success_count += 1
            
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
    print(f"   Fast Success Rate: {fast_success_count / max(1, success_count):.2%}")
    print(f"   Best Episode Reward: {np.max(total_rewards):.2f}")
    print(f"   Average Steps: {np.mean([len(total_rewards)]):.1f}")

def main():
    parser = argparse.ArgumentParser(description="Train or test aggressive PPO agent")
    parser.add_argument("--mode", choices=["train", "test"], default="train",
                       help="Mode: train or test")
    parser.add_argument("--timesteps", type=int, default=100000,
                       help="Total timesteps for training")
    parser.add_argument("--learning_rate", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--n_steps", type=int, default=2048,
                       help="Number of steps per update")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size")
    parser.add_argument("--n_epochs", type=int, default=10,
                       help="Number of epochs per update")
    parser.add_argument("--save_path", type=str, default="experiments/aggressive_ppo",
                       help="Path to save/load model")
    parser.add_argument("--test", type=str, default=None,
                       help="Path to model for testing")
    parser.add_argument("--test_episodes", type=int, default=5,
                       help="Number of test episodes")
    parser.add_argument("--no_render", action="store_true",
                       help="Disable rendering during testing")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_aggressive_ppo(
            total_timesteps=args.timesteps,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            save_path=args.save_path
        )
    elif args.mode == "test":
        model_path = args.test or args.save_path
        test_aggressive_model(
            model_path=model_path,
            test_episodes=args.test_episodes,
            render=not args.no_render
        )

if __name__ == "__main__":
    main()
