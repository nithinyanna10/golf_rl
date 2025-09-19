#!/usr/bin/env python3
"""
Test script to compare different agents
"""

import numpy as np
import time
from sai_rl import SAIClient
from src.agents.random_agent import RandomAgent
from src.agents.heuristic_agent import HeuristicAgent

def test_agent(agent, env, num_episodes=5, max_steps=150, render=False):
    """Test an agent and return performance metrics"""
    print(f"🧪 Testing {agent.__class__.__name__}...")
    
    episode_rewards = []
    episode_successes = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        agent.reset()
        
        episode_reward = 0
        episode_steps = 0
        
        for step in range(max_steps):
            # Get action from agent
            action = agent.act(obs, deterministic=True)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Update agent
            agent.step(obs, reward, terminated, truncated, info)
            
            episode_reward += reward
            episode_steps += 1
            
            if render:
                time.sleep(0.05)  # Slow down for visualization
            
            if terminated or truncated:
                break
        
        # Record episode results
        episode_rewards.append(episode_reward)
        episode_successes.append(info.get('success', False))
        episode_lengths.append(episode_steps)
        
        print(f"  Episode {episode + 1}: Reward = {episode_reward:.2f}, "
              f"Steps = {episode_steps}, Success = {info.get('success', False)}")
    
    # Calculate metrics
    avg_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    success_rate = np.mean(episode_successes)
    avg_length = np.mean(episode_lengths)
    
    print(f"📊 {agent.__class__.__name__} Results:")
    print(f"  Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"  Success Rate: {success_rate:.1%}")
    print(f"  Average Episode Length: {avg_length:.1f} steps")
    print(f"  Best Episode Reward: {np.max(episode_rewards):.2f}")
    print()
    
    return {
        'avg_reward': avg_reward,
        'std_reward': std_reward,
        'success_rate': success_rate,
        'avg_length': avg_length,
        'episode_rewards': episode_rewards,
        'episode_successes': episode_successes
    }

def main():
    print("🚀 Agent Comparison Test")
    print("=" * 50)
    
    # Create environment
    print("📡 Connecting to SAI...")
    sai = SAIClient("FrankaIkGolfCourseEnv-v0")
    
    print("🏌️ Creating environment...")
    env = sai.make_env(render_mode="human", hide_overlay=False)
    
    # Create agents
    random_agent = RandomAgent(env.action_space, env.observation_space)
    heuristic_agent = HeuristicAgent(env.action_space, env.observation_space)
    
    agents = [random_agent, heuristic_agent]
    results = {}
    
    try:
        # Test each agent
        for agent in agents:
            results[agent.__class__.__name__] = test_agent(
                agent, env, num_episodes=3, max_steps=150, render=True
            )
            
            # Pause between agents
            print("⏸️ Pausing 3 seconds before next agent...")
            time.sleep(3)
        
        # Compare results
        print("🏆 Final Comparison:")
        print("=" * 50)
        
        for agent_name, result in results.items():
            print(f"{agent_name:15} | "
                  f"Reward: {result['avg_reward']:6.2f} ± {result['std_reward']:5.2f} | "
                  f"Success: {result['success_rate']:5.1%} | "
                  f"Length: {result['avg_length']:5.1f}")
        
        # Find best agent
        best_agent = max(results.keys(), key=lambda k: results[k]['avg_reward'])
        print(f"\n🥇 Best Agent: {best_agent}")
        
    finally:
        env.close()
        print("\n✅ Agent comparison completed!")

if __name__ == "__main__":
    main()
