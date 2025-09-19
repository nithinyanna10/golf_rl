#!/usr/bin/env python3
"""
Simple Test Script for Aggressive Grasp Model
Tests without multiprocessing issues
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import numpy as np

from environment.aggressive_grasp_wrapper import AggressiveGraspWrapper
from sai_rl import SAIClient

def test_aggressive_grasp_simple(
    model_path: str,
    test_episodes: int = 5,
    render: bool = True
):
    """Test the aggressive grasp model with simple setup"""
    
    print(f"🧪 Testing Aggressive Grasp Model from {model_path}")
    print("=" * 50)
    
    # Create single environment for testing
    sai = SAIClient(comp_id="franka-ml-hiring")
    base_env = sai.make_env(render_mode="human" if render else None, hide_overlay=False)
    env = AggressiveGraspWrapper(base_env)
    
    # Create simple vectorized environment
    vec_env = DummyVecEnv([lambda: env])
    
    # Load normalization stats if available
    normalize_path = f"{model_path}_vec_normalize.pkl"
    if os.path.exists(normalize_path):
        vec_env = VecNormalize.load(normalize_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print(f"📊 Loaded normalization stats from {normalize_path}")
    
    # Load model
    model = PPO.load(model_path, env=vec_env)
    print(f"🤖 Loaded model with {model.num_timesteps:,} timesteps")
    
    # Test episodes
    total_rewards = []
    success_count = 0
    grasp_count = 0
    hit_count = 0
    grasp_attempts_total = 0
    
    for episode in range(test_episodes):
        print(f"\n🎮 Episode {episode + 1}/{test_episodes}")
        
        obs = vec_env.reset()
        episode_reward = 0
        step_count = 0
        
        while True:
            # Get action from trained model
            action, _ = model.predict(obs, deterministic=True)
            
            # Take step
            obs, reward, done, info = vec_env.step(action)
            episode_reward += reward[0]
            step_count += 1
            
            # Check if episode is done
            if done[0]:
                break
        
        total_rewards.append(episode_reward)
        
        # Check success metrics
        if hasattr(env, 'episode_success') and env.episode_success:
            success_count += 1
        if hasattr(env, 'grasp_attempted') and env.grasp_attempted:
            grasp_count += 1
        if hasattr(env, 'ball_hit') and env.ball_hit:
            hit_count += 1
        
        # Get grasp attempts from wrapper
        if hasattr(env, 'grasp_attempts'):
            grasp_attempts_total += env.grasp_attempts
        
        print(f"📊 Episode {episode + 1}: Reward={episode_reward:.2f}, Steps={step_count}")
        if hasattr(env, 'grasp_attempts'):
            print(f"🤏 Grasp attempts: {env.grasp_attempts}")
        if hasattr(env, 'close_to_club'):
            print(f"🎯 Close to club: {env.close_to_club}")
        if hasattr(env, 'steps_close_without_grasp'):
            print(f"⏰ Steps close without grasp: {env.steps_close_without_grasp}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("📈 TEST RESULTS SUMMARY")
    print("=" * 50)
    print(f"🎯 Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"✅ Success Rate: {success_count}/{test_episodes} ({success_count/test_episodes:.1%})")
    print(f"🤏 Grasp Rate: {grasp_count}/{test_episodes} ({grasp_count/test_episodes:.1%})")
    print(f"🏌️ Hit Rate: {hit_count}/{test_episodes} ({hit_count/test_episodes:.1%})")
    print(f"🎯 Total Grasp Attempts: {grasp_attempts_total}")
    print(f"🎯 Avg Grasp Attempts per Episode: {grasp_attempts_total/test_episodes:.1f}")
    
    vec_env.close()

def main():
    parser = argparse.ArgumentParser(description="Test Aggressive Grasp Model")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to the trained model")
    parser.add_argument("--test_episodes", type=int, default=5,
                       help="Number of test episodes")
    parser.add_argument("--render", action="store_true",
                       help="Render during testing")
    
    args = parser.parse_args()
    
    test_aggressive_grasp_simple(
        model_path=args.model_path,
        test_episodes=args.test_episodes,
        render=args.render
    )

if __name__ == "__main__":
    main()
