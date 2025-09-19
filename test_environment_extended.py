#!/usr/bin/env python3
"""
Extended environment test for Franka Golf RL
Runs for longer to observe environment behavior
"""

import numpy as np
import time
from sai_rl import SAIClient
from src.environment.observation_parser import ObservationParser

def test_environment_extended():
    """Extended test of the Franka Golf environment"""
    print("🚀 Extended Franka Golf Environment Test...")
    
    try:
        # Create SAI client
        print("📡 Connecting to SAI...")
        sai = SAIClient("FrankaIkGolfCourseEnv-v0")
        
        # Create environment with rendering
        print("🏌️ Creating environment with rendering...")
        env = sai.make_env(render_mode="human", hide_overlay=False)
        
        # Initialize observation parser
        parser = ObservationParser()
        
        print(f"✅ Environment created successfully!")
        print(f"📊 Action space: {env.action_space}")
        print(f"👁️ Observation space: {env.observation_space}")
        
        # Test multiple episodes
        num_episodes = 3
        max_steps_per_episode = 100
        
        for episode in range(num_episodes):
            print(f"\n🎯 Episode {episode + 1}/{num_episodes}")
            print("=" * 50)
            
            obs, info = env.reset()
            episode_reward = 0
            episode_steps = 0
            
            print(f"📊 Initial observation shape: {obs.shape}")
            
            # Parse and display initial observation
            parser.print_observation_summary(obs)
            
            # Run episode
            for step in range(max_steps_per_episode):
                # Take random action
                action = env.action_space.sample()
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                episode_steps += 1
                
                # Print step info every 10 steps
                if step % 10 == 0:
                    print(f"Step {step + 1}: Reward = {reward:.3f}, Total = {episode_reward:.3f}")
                    
                    # Parse observation and show key metrics
                    distances = parser.get_distances(obs)
                    progress = parser.get_task_progress(obs)
                    
                    print(f"  Ball to Hole: {distances['ball_to_hole']:.4f}")
                    print(f"  EE to Club: {distances['ee_to_club']:.4f}")
                    print(f"  Grasp Progress: {progress['grasp_progress']:.3f}")
                    print(f"  Ball Progress: {progress['ball_progress']:.3f}")
                    print(f"  Is Grasped: {progress['is_grasped']}")
                    print(f"  Ball in Hole: {progress['ball_in_hole']}")
                    print(f"  Success: {info.get('success', False)}")
                
                # Pause to observe
                time.sleep(0.1)
                
                if terminated or truncated:
                    print(f"Episode ended at step {step + 1}")
                    break
            
            print(f"\n📈 Episode {episode + 1} Summary:")
            print(f"  Total Steps: {episode_steps}")
            print(f"  Total Reward: {episode_reward:.3f}")
            print(f"  Average Reward: {episode_reward/episode_steps:.3f}")
            print(f"  Final Success: {info.get('success', False)}")
            
            # Final observation summary
            print("\n📊 Final Observation Summary:")
            parser.print_observation_summary(obs)
            
            # Pause between episodes
            if episode < num_episodes - 1:
                print("\n⏸️ Pausing 3 seconds before next episode...")
                time.sleep(3)
        
        env.close()
        print("\n✅ Extended environment test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during extended environment test: {e}")
        import traceback
        traceback.print_exc()

def test_manual_control():
    """Test manual control of the environment"""
    print("\n🎮 Testing Manual Control...")
    
    try:
        # Create SAI client
        sai = SAIClient("FrankaIkGolfCourseEnv-v0")
        env = sai.make_env(render_mode="human", hide_overlay=False)
        parser = ObservationParser()
        
        obs, info = env.reset()
        print("Environment reset. You can observe the robot.")
        print("Press Ctrl+C to stop.")
        
        # Simple manual control loop
        while True:
            # Take a small action (mostly zeros with small random component)
            action = np.random.normal(0, 0.1, 7)  # Small random actions
            action = np.clip(action, -1, 1)
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Show current state
            distances = parser.get_distances(obs)
            progress = parser.get_task_progress(obs)
            
            print(f"\rReward: {reward:.3f} | Ball-Hole: {distances['ball_to_hole']:.3f} | "
                  f"EE-Club: {distances['ee_to_club']:.3f} | Grasped: {progress['is_grasped']} | "
                  f"Success: {info.get('success', False)}", end="")
            
            time.sleep(0.1)
            
            if terminated or truncated:
                print(f"\nEpisode ended!")
                break
        
        env.close()
        
    except KeyboardInterrupt:
        print("\n\n⏹️ Manual control stopped by user.")
        env.close()
    except Exception as e:
        print(f"❌ Error during manual control: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Run extended test
    test_environment_extended()
    
    # Ask if user wants to try manual control
    try:
        response = input("\n🎮 Would you like to try manual control? (y/n): ")
        if response.lower() == 'y':
            test_manual_control()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
