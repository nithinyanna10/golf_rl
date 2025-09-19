#!/usr/bin/env python3
"""
Model visualization script for Franka Golf RL
Runs trained models and visualizes their behavior
"""

import numpy as np
import time
import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from sai_rl import SAIClient
from environment.observation_parser import ObservationParser

class ModelVisualizer:
    """Visualizer for trained models"""
    
    def __init__(self, render_mode="human", hide_overlay=False):
        self.render_mode = render_mode
        self.hide_overlay = hide_overlay
        self.parser = ObservationParser()
        
    def create_environment(self):
        """Create the environment"""
        print("📡 Connecting to SAI...")
        sai = SAIClient("FrankaIkGolfCourseEnv-v0")
        
        print("🏌️ Creating environment...")
        env = sai.make_env(render_mode=self.render_mode, hide_overlay=self.hide_overlay)
        
        return env
    
    def random_agent(self, env, num_episodes=5, max_steps=200, delay=0.1):
        """Run random agent"""
        print(f"🎲 Running Random Agent for {num_episodes} episodes...")
        
        episode_rewards = []
        episode_successes = []
        
        for episode in range(num_episodes):
            print(f"\n🎯 Episode {episode + 1}/{num_episodes}")
            print("=" * 40)
            
            obs, info = env.reset()
            episode_reward = 0
            episode_steps = 0
            
            # Show initial state
            distances = self.parser.get_distances(obs)
            print(f"Initial Ball-Hole Distance: {distances['ball_to_hole']:.4f}")
            
            for step in range(max_steps):
                # Take random action
                action = env.action_space.sample()
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                episode_steps += 1
                
                # Show progress every 20 steps
                if step % 20 == 0:
                    distances = self.parser.get_distances(obs)
                    progress = self.parser.get_task_progress(obs)
                    
                    print(f"Step {step + 1}: Reward = {reward:.3f} | "
                          f"Ball-Hole: {distances['ball_to_hole']:.3f} | "
                          f"Grasped: {progress['is_grasped']} | "
                          f"Success: {info.get('success', False)}")
                
                # Pause to observe
                time.sleep(delay)
                
                if terminated or truncated:
                    break
            
            # Episode summary
            final_distances = self.parser.get_distances(obs)
            final_progress = self.parser.get_task_progress(obs)
            success = info.get('success', False)
            
            episode_rewards.append(episode_reward)
            episode_successes.append(success)
            
            print(f"\n📈 Episode {episode + 1} Summary:")
            print(f"  Steps: {episode_steps}")
            print(f"  Total Reward: {episode_reward:.3f}")
            print(f"  Final Ball-Hole Distance: {final_distances['ball_to_hole']:.4f}")
            print(f"  Success: {success}")
            
            # Pause between episodes
            if episode < num_episodes - 1:
                print("⏸️ Pausing 2 seconds...")
                time.sleep(2)
        
        # Overall summary
        print(f"\n🎯 Random Agent Summary:")
        print(f"  Average Reward: {np.mean(episode_rewards):.3f} ± {np.std(episode_rewards):.3f}")
        print(f"  Success Rate: {np.mean(episode_successes):.1%}")
        print(f"  Best Episode Reward: {np.max(episode_rewards):.3f}")
    
    def heuristic_agent(self, env, num_episodes=5, max_steps=200, delay=0.1):
        """Run simple heuristic agent"""
        print(f"🧠 Running Heuristic Agent for {num_episodes} episodes...")
        
        episode_rewards = []
        episode_successes = []
        
        for episode in range(num_episodes):
            print(f"\n🎯 Episode {episode + 1}/{num_episodes}")
            print("=" * 40)
            
            obs, info = env.reset()
            episode_reward = 0
            episode_steps = 0
            grasped = False
            
            # Show initial state
            distances = self.parser.get_distances(obs)
            print(f"Initial Ball-Hole Distance: {distances['ball_to_hole']:.4f}")
            
            for step in range(max_steps):
                # Simple heuristic: move towards club, then ball, then hole
                obs_components = self.parser.parse(obs)
                distances = self.parser.get_distances(obs)
                
                # Initialize action
                action = np.zeros(7)
                
                if not grasped:
                    # Phase 1: Move towards club
                    ee_pos = obs_components.joint_positions[:3]
                    club_pos = obs_components.club_position
                    
                    # Calculate direction to club
                    direction = club_pos - ee_pos
                    direction = direction / (np.linalg.norm(direction) + 1e-8)
                    
                    # Set position action
                    action[:3] = direction * 0.1  # Small step towards club
                    
                    # Try to grasp when close
                    if distances['ee_to_club'] < 0.2:
                        action[6] = -1  # Close gripper
                        grasped = True
                        print(f"Step {step + 1}: Attempting to grasp club")
                else:
                    # Phase 2: Move towards ball
                    ee_pos = obs_components.joint_positions[:3]
                    ball_pos = obs_components.ball_position
                    
                    # Calculate direction to ball
                    direction = ball_pos - ee_pos
                    direction = direction / (np.linalg.norm(direction) + 1e-8)
                    
                    # Set position action
                    action[:3] = direction * 0.1
                    
                    # Try to hit ball when close
                    if distances['ee_to_ball'] < 0.3:
                        # Swing action
                        action[:3] = direction * 0.3  # Stronger hit
                        print(f"Step {step + 1}: Attempting to hit ball")
                
                # Clip action
                action = np.clip(action, -1, 1)
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                episode_steps += 1
                
                # Show progress every 20 steps
                if step % 20 == 0:
                    distances = self.parser.get_distances(obs)
                    progress = self.parser.get_task_progress(obs)
                    
                    print(f"Step {step + 1}: Reward = {reward:.3f} | "
                          f"Ball-Hole: {distances['ball_to_hole']:.3f} | "
                          f"Grasped: {grasped} | "
                          f"Success: {info.get('success', False)}")
                
                # Pause to observe
                time.sleep(delay)
                
                if terminated or truncated:
                    break
            
            # Episode summary
            final_distances = self.parser.get_distances(obs)
            success = info.get('success', False)
            
            episode_rewards.append(episode_reward)
            episode_successes.append(success)
            
            print(f"\n📈 Episode {episode + 1} Summary:")
            print(f"  Steps: {episode_steps}")
            print(f"  Total Reward: {episode_reward:.3f}")
            print(f"  Final Ball-Hole Distance: {final_distances['ball_to_hole']:.4f}")
            print(f"  Success: {success}")
            
            # Pause between episodes
            if episode < num_episodes - 1:
                print("⏸️ Pausing 2 seconds...")
                time.sleep(2)
        
        # Overall summary
        print(f"\n🧠 Heuristic Agent Summary:")
        print(f"  Average Reward: {np.mean(episode_rewards):.3f} ± {np.std(episode_rewards):.3f}")
        print(f"  Success Rate: {np.mean(episode_successes):.1%}")
        print(f"  Best Episode Reward: {np.max(episode_rewards):.3f}")
    
    def load_and_run_model(self, model_path, env, num_episodes=5, max_steps=200, delay=0.1):
        """Load and run a trained model"""
        print(f"🤖 Loading model from {model_path}...")
        
        try:
            # This will be implemented when we have trained models
            # For now, just run random agent
            print("⚠️ Model loading not implemented yet. Running random agent instead.")
            self.random_agent(env, num_episodes, max_steps, delay)
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("Falling back to random agent...")
            self.random_agent(env, num_episodes, max_steps, delay)

def main():
    parser = argparse.ArgumentParser(description="Visualize Franka Golf RL models")
    parser.add_argument("--agent", type=str, default="random", 
                       choices=["random", "heuristic", "model"],
                       help="Type of agent to run")
    parser.add_argument("--model_path", type=str, default=None,
                       help="Path to trained model (for model agent)")
    parser.add_argument("--episodes", type=int, default=3,
                       help="Number of episodes to run")
    parser.add_argument("--max_steps", type=int, default=150,
                       help="Maximum steps per episode")
    parser.add_argument("--delay", type=float, default=0.1,
                       help="Delay between steps (seconds)")
    parser.add_argument("--no_overlay", action="store_true",
                       help="Hide environment overlay")
    
    args = parser.parse_args()
    
    # Create visualizer
    visualizer = ModelVisualizer(
        render_mode="human",
        hide_overlay=args.no_overlay
    )
    
    # Create environment
    env = visualizer.create_environment()
    
    try:
        # Run appropriate agent
        if args.agent == "random":
            visualizer.random_agent(env, args.episodes, args.max_steps, args.delay)
        elif args.agent == "heuristic":
            visualizer.heuristic_agent(env, args.episodes, args.max_steps, args.delay)
        elif args.agent == "model":
            if args.model_path is None:
                print("❌ Model path required for model agent")
                return
            visualizer.load_and_run_model(args.model_path, env, args.episodes, args.max_steps, args.delay)
    
    finally:
        env.close()
        print("\n✅ Visualization completed!")

if __name__ == "__main__":
    main()
