#!/usr/bin/env python3
"""
Streamlit dashboard for Franka Golf RL
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from sai_rl import SAIClient
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from environment.observation_parser import ObservationParser

# Page config
st.set_page_config(
    page_title="Franka Golf RL Dashboard",
    page_icon="🏌️",
    layout="wide"
)

# Title
st.title("🏌️ Franka Golf RL Dashboard")
st.markdown("Monitor and visualize Franka Golf reinforcement learning experiments")

# Sidebar
st.sidebar.header("🎮 Controls")

# Agent selection
agent_type = st.sidebar.selectbox(
    "Select Agent",
    ["Random", "Heuristic", "PPO", "SAC"],
    index=1
)

# Environment parameters
num_episodes = st.sidebar.slider("Number of Episodes", 1, 10, 3)
max_steps = st.sidebar.slider("Max Steps per Episode", 50, 200, 150)
delay = st.sidebar.slider("Step Delay (seconds)", 0.0, 0.5, 0.1, 0.01)

# Run button
if st.sidebar.button("🚀 Run Experiment", type="primary"):
    st.session_state.run_experiment = True
else:
    st.session_state.run_experiment = False

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📊 Live Environment")
    
    # Environment display placeholder
    env_placeholder = st.empty()
    
    if st.session_state.get('run_experiment', False):
        with st.spinner("Running experiment..."):
            # Create environment
            sai = SAIClient("FrankaIkGolfCourseEnv-v0")
            env = sai.make_env(render_mode="rgb_array", hide_overlay=False)
            
            # Create agent
            if agent_type == "Random":
                agent = RandomAgent(env.action_space, env.observation_space)
            elif agent_type == "Heuristic":
                agent = HeuristicAgent(env.action_space, env.observation_space)
            else:
                st.error(f"Agent type {agent_type} not implemented yet")
                st.stop()
            
            # Initialize parser
            parser = ObservationParser()
            
            # Run experiment
            episode_rewards = []
            episode_successes = []
            episode_lengths = []
            step_data = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for episode in range(num_episodes):
                status_text.text(f"Episode {episode + 1}/{num_episodes}")
                
                obs, info = env.reset()
                agent.reset()
                
                episode_reward = 0
                episode_steps = 0
                
                for step in range(max_steps):
                    # Get action
                    action = agent.act(obs, deterministic=True)
                    
                    # Step environment
                    obs, reward, terminated, truncated, info = env.step(action)
                    
                    # Update agent
                    agent.step(obs, reward, terminated, truncated, info)
                    
                    episode_reward += reward
                    episode_steps += 1
                    
                    # Parse observation
                    distances = parser.get_distances(obs)
                    progress = parser.get_task_progress(obs)
                    
                    # Record step data
                    step_data.append({
                        'episode': episode + 1,
                        'step': step + 1,
                        'reward': reward,
                        'cumulative_reward': episode_reward,
                        'ball_to_hole': distances['ball_to_hole'],
                        'ee_to_club': distances['ee_to_club'],
                        'grasp_progress': progress['grasp_progress'],
                        'ball_progress': progress['ball_progress'],
                        'is_grasped': progress['is_grasped'],
                        'ball_in_hole': progress['ball_in_hole'],
                        'success': info.get('success', False)
                    })
                    
                    # Update progress
                    progress_bar.progress((episode * max_steps + step + 1) / (num_episodes * max_steps))
                    
                    if terminated or truncated:
                        break
                
                # Record episode results
                episode_rewards.append(episode_reward)
                episode_successes.append(info.get('success', False))
                episode_lengths.append(episode_steps)
                
                # Update status
                status_text.text(f"Episode {episode + 1} completed: Reward = {episode_reward:.2f}, Success = {info.get('success', False)}")
            
            env.close()
            
            # Store results in session state
            st.session_state.results = {
                'episode_rewards': episode_rewards,
                'episode_successes': episode_successes,
                'episode_lengths': episode_lengths,
                'step_data': step_data,
                'agent_type': agent_type
            }
            
            st.success("Experiment completed!")

with col2:
    st.header("📈 Metrics")
    
    if 'results' in st.session_state:
        results = st.session_state.results
        
        # Episode metrics
        avg_reward = np.mean(results['episode_rewards'])
        std_reward = np.std(results['episode_rewards'])
        success_rate = np.mean(results['episode_successes'])
        avg_length = np.mean(results['episode_lengths'])
        
        # Display metrics
        st.metric("Average Reward", f"{avg_reward:.2f} ± {std_reward:.2f}")
        st.metric("Success Rate", f"{success_rate:.1%}")
        st.metric("Average Length", f"{avg_length:.1f} steps")
        st.metric("Best Reward", f"{np.max(results['episode_rewards']):.2f}")
        
        # Agent info
        st.subheader("🤖 Agent Info")
        st.write(f"**Type:** {results['agent_type']}")
        st.write(f"**Episodes:** {len(results['episode_rewards'])}")
        st.write(f"**Total Steps:** {sum(results['episode_lengths'])}")

# Results section
if 'results' in st.session_state:
    st.header("📊 Detailed Results")
    
    results = st.session_state.results
    
    # Create tabs for different visualizations
    tab1, tab2, tab3 = st.tabs(["Episode Performance", "Step-by-Step Analysis", "Raw Data"])
    
    with tab1:
        # Episode rewards plot
        fig = px.line(
            x=list(range(1, len(results['episode_rewards']) + 1)),
            y=results['episode_rewards'],
            title="Episode Rewards",
            labels={'x': 'Episode', 'y': 'Total Reward'}
        )
        fig.add_hline(y=np.mean(results['episode_rewards']), line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)
        
        # Success rate
        success_df = pd.DataFrame({
            'Episode': range(1, len(results['episode_successes']) + 1),
            'Success': results['episode_successes']
        })
        fig = px.bar(success_df, x='Episode', y='Success', title="Episode Success")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        if results['step_data']:
            step_df = pd.DataFrame(results['step_data'])
            
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Cumulative Reward', 'Ball to Hole Distance', 
                              'Grasp Progress', 'Ball Progress')
            )
            
            # Cumulative reward
            fig.add_trace(
                go.Scatter(x=step_df['step'], y=step_df['cumulative_reward'], 
                          mode='lines', name='Cumulative Reward'),
                row=1, col=1
            )
            
            # Ball to hole distance
            fig.add_trace(
                go.Scatter(x=step_df['step'], y=step_df['ball_to_hole'], 
                          mode='lines', name='Ball to Hole'),
                row=1, col=2
            )
            
            # Grasp progress
            fig.add_trace(
                go.Scatter(x=step_df['step'], y=step_df['grasp_progress'], 
                          mode='lines', name='Grasp Progress'),
                row=2, col=1
            )
            
            # Ball progress
            fig.add_trace(
                go.Scatter(x=step_df['step'], y=step_df['ball_progress'], 
                          mode='lines', name='Ball Progress'),
                row=2, col=2
            )
            
            fig.update_layout(height=600, title_text="Step-by-Step Analysis")
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        if results['step_data']:
            step_df = pd.DataFrame(results['step_data'])
            st.dataframe(step_df, use_container_width=True)

# Environment info
st.sidebar.header("ℹ️ Environment Info")
st.sidebar.markdown("""
**Action Space:** 7-dimensional continuous
- [0-2]: End-effector position delta
- [3-5]: End-effector orientation delta  
- [6]: Gripper control

**Observation Space:** 31-dimensional continuous
- [0-8]: Joint positions
- [9-17]: Joint velocities
- [18-20]: Ball position
- [21-23]: Club position
- [24-27]: Club orientation
- [28-30]: Hole position
""")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**Franka Golf RL Challenge**")
st.sidebar.markdown("Built with Streamlit 🎈")
