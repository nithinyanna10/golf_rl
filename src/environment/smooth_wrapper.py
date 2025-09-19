"""
Smooth Environment Wrapper for Franka Golf RL
Designed for smooth, controlled movements like the best submissions
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Any, Optional
import math

from .observation_parser import ObservationParser

class SmoothFrankaGolfWrapper(gym.Wrapper):
    """
    Smooth wrapper for Franka Golf environment with:
    - Gentle reward shaping for smooth execution
    - Controlled movement incentives
    - Moderate time pressure
    - Smooth velocity rewards
    """
    
    def __init__(self, env, **kwargs):
        super().__init__(env)
        
        # Initialize observation parser
        self.parser = ObservationParser()
        
        # Training state tracking
        self.episode_count = 0
        self.total_steps = 0
        self.episode_reward = 0.0
        self.episode_length = 0
        
        # Smooth reward shaping parameters
        self.reward_weights = {
            'distance_to_club': 0.5,       # Very gentle club attraction
            'distance_to_ball': 0.3,       # Very gentle ball attraction
            'ball_to_hole': 0.8,           # Gentle hole attraction
            'grasp_bonus': 10.0,           # Moderate grasp bonus
            'hit_bonus': 20.0,             # Moderate hit bonus
            'success_bonus': 100.0,        # Large success bonus
            'velocity_penalty': 0.1,       # Strong velocity penalty
            'time_penalty': 0.005,         # Very gentle time pressure
            'smoothness_bonus': 2.0,       # Strong reward for smooth movements
            'efficiency_bonus': 1.0,       # Small bonus for controlled progress
            'overshoot_penalty': 1.0,      # Strong penalty for overshooting targets
            'jerk_penalty': 0.5,           # Penalty for sudden movements
            'stability_bonus': 1.5         # Bonus for stable positioning
        }
        
        # Performance tracking
        self.best_reward = -float('inf')
        self.success_count = 0
        self.grasp_count = 0
        self.hit_count = 0
        self.smooth_movement_count = 0
        
        # Movement tracking
        self.last_ee_pos = None
        self.last_velocity = None
        
        # Update observation space
        self._update_observation_space()
        
        print(f"🌊 Smooth Franka Golf Wrapper initialized")
        print(f"📊 Observation space: {self.observation_space.shape}")
        print(f"🎮 Action space: {self.action_space.shape}")
    
    def _update_observation_space(self):
        """Update observation space to include enhanced features"""
        
        # Base observation: 31 dimensions
        base_obs_dim = 31
        
        # Enhanced features:
        # - Distance features (4)
        # - Progress indicators (4) 
        # - Velocity features (3)
        # - Relative positions (6)
        # - Task state indicators (3)
        # - Smoothness indicators (2)
        enhanced_features = 4 + 4 + 3 + 6 + 3 + 2
        
        total_obs_dim = base_obs_dim + enhanced_features
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_obs_dim,),
            dtype=np.float32
        )
    
    def _preprocess_observation(self, obs: np.ndarray) -> np.ndarray:
        """Enhanced observation preprocessing with smoothness tracking"""
        
        # Parse base observation
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        # Get joint velocities (indices 9-17 in original obs)
        joint_velocities = obs[9:18]
        
        # Calculate relative positions
        ee_pos = parsed.joint_positions[:3]  # End-effector position from joint positions
        club_pos = parsed.club_position
        ball_pos = parsed.ball_position
        hole_pos = parsed.hole_position
        
        # Relative positions (normalized)
        ee_to_club_rel = club_pos - ee_pos
        ee_to_ball_rel = ball_pos - ee_pos
        ball_to_hole_rel = hole_pos - ball_pos
        
        # Calculate smoothness indicators
        current_velocity = np.linalg.norm(joint_velocities[:7])
        smoothness_score = 0.0
        
        if self.last_velocity is not None:
            # Reward for consistent velocity (not too fast, not too slow)
            velocity_change = abs(current_velocity - self.last_velocity)
            if velocity_change < 0.5 and 0.1 < current_velocity < 1.5:
                smoothness_score = 1.0
        
        # Enhanced features
        enhanced_features = [
            # Distance features (normalized)
            distances['ee_to_club'],
            distances['ball_to_hole'],
            distances['club_to_ball'],
            distances['ee_to_ball'],
            
            # Progress indicators
            progress['grasp_progress'],
            progress['ball_progress'],
            progress['is_grasped'],
            progress['ball_in_hole'],
            
            # Velocity features (magnitude and direction)
            current_velocity,  # Current arm velocity magnitude
            np.linalg.norm(joint_velocities[7:]),  # Gripper velocity magnitude
            np.mean(np.abs(joint_velocities)),     # Average velocity
            
            # Relative positions (normalized)
            ee_to_club_rel[0], ee_to_club_rel[1], ee_to_club_rel[2],
            ee_to_ball_rel[0], ee_to_ball_rel[1], ee_to_ball_rel[2],
            
            # Task state indicators
            float(progress['is_grasped']),
            float(progress['ball_in_hole']),
            float(self.episode_length / 650.0),  # Episode progress
            
            # Smoothness indicators
            smoothness_score,
            float(self.episode_length / 100.0),  # Progress indicator
        ]
        
        # Update tracking
        self.last_ee_pos = ee_pos.copy()
        self.last_velocity = current_velocity
        
        # Normalize enhanced features
        enhanced_features = np.array(enhanced_features, dtype=np.float32)
        
        # Clip extreme values
        enhanced_features = np.clip(enhanced_features, -10.0, 10.0)
        
        # Concatenate with original observation
        enhanced_obs = np.concatenate([obs, enhanced_features])
        
        return enhanced_obs
    
    def _apply_reward_shaping(self, reward: float, obs: np.ndarray, info: Dict) -> float:
        """Very smooth reward shaping for gentle, controlled movements"""
        
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        shaped_reward = reward  # Start with original reward
        
        # Very gentle distance-based rewards (much smaller)
        shaped_reward += self.reward_weights['distance_to_club'] * (1.0 - distances['ee_to_club']) * 0.1
        shaped_reward += self.reward_weights['distance_to_ball'] * (1.0 - distances['ee_to_ball']) * 0.1
        shaped_reward += self.reward_weights['ball_to_hole'] * (1.0 - distances['ball_to_hole']) * 0.1
        
        # Task completion bonuses
        if progress['is_grasped'] and not hasattr(self, '_grasp_bonus_given'):
            shaped_reward += self.reward_weights['grasp_bonus']
            self._grasp_bonus_given = True
            self.grasp_count += 1
        
        if info.get('ball_hit', False) and not hasattr(self, '_hit_bonus_given'):
            shaped_reward += self.reward_weights['hit_bonus']
            self._hit_bonus_given = True
            self.hit_count += 1
        
        if info.get('success', False):
            shaped_reward += self.reward_weights['success_bonus']
            self.success_count += 1
        
        # Movement analysis
        joint_velocities = obs[9:18]
        velocity_magnitude = np.linalg.norm(joint_velocities[:7])
        
        # Strong reward for very smooth, slow movements
        if 0.05 < velocity_magnitude < 0.5:  # Very slow, controlled range
            shaped_reward += self.reward_weights['smoothness_bonus']
            self.smooth_movement_count += 1
        
        # Strong penalty for any fast movement
        if velocity_magnitude > 1.0:
            shaped_reward -= self.reward_weights['velocity_penalty'] * velocity_magnitude * 2.0
        
        # Extra penalty for very fast movement
        if velocity_magnitude > 1.5:
            shaped_reward -= self.reward_weights['jerk_penalty'] * velocity_magnitude
        
        # Jerk penalty for sudden velocity changes
        if self.last_velocity is not None:
            velocity_change = abs(velocity_magnitude - self.last_velocity)
            if velocity_change > 0.3:  # Sudden movement
                shaped_reward -= self.reward_weights['jerk_penalty'] * velocity_change
        
        # Stability bonus for staying near targets
        if distances['ee_to_club'] < 0.1 and velocity_magnitude < 0.3:
            shaped_reward += self.reward_weights['stability_bonus']
        
        # Very gentle time pressure
        time_penalty = self.reward_weights['time_penalty'] * self.episode_length * 0.1
        shaped_reward -= time_penalty
        
        # Small efficiency bonus for very controlled progress
        if self.episode_length < 300 and distances['ee_to_club'] < 0.1 and velocity_magnitude < 0.5:
            shaped_reward += self.reward_weights['efficiency_bonus']
        
        # Strong overshoot penalty (prevents any rushing)
        if distances['ee_to_club'] < 0.03 and velocity_magnitude > 0.8:
            shaped_reward -= self.reward_weights['overshoot_penalty'] * 2.0
        
        # Penalty for moving away from targets
        if hasattr(self, 'last_ee_pos') and self.last_ee_pos is not None:
            ee_pos = parsed.joint_positions[:3]
            movement_toward_club = np.dot(ee_pos - self.last_ee_pos, 
                                        parsed.club_position - self.last_ee_pos)
            if movement_toward_club < 0 and distances['ee_to_club'] < 0.2:
                shaped_reward -= 0.5  # Penalty for moving away when close
        
        return shaped_reward
    
    def reset(self, **kwargs):
        """Reset environment and wrapper state"""
        
        obs, info = self.env.reset(**kwargs)
        
        # Reset episode state
        self.episode_reward = 0.0
        self.episode_length = 0
        self._grasp_bonus_given = False
        self._hit_bonus_given = False
        
        # Reset movement tracking
        self.last_ee_pos = None
        self.last_velocity = None
        
        # Preprocess observation
        enhanced_obs = self._preprocess_observation(obs)
        
        return enhanced_obs, info
    
    def step(self, action):
        """Take step with enhanced observation and reward processing"""
        
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Update episode tracking
        self.episode_reward += reward
        self.episode_length += 1
        self.total_steps += 1
        
        # Apply reward shaping
        shaped_reward = self._apply_reward_shaping(reward, obs, info)
        
        # Preprocess observation
        enhanced_obs = self._preprocess_observation(obs)
        
        # Update best reward
        if shaped_reward > self.best_reward:
            self.best_reward = shaped_reward
        
        # Episode end handling
        if terminated or truncated:
            self.episode_count += 1
            
            # Log episode statistics
            if self.episode_count % 10 == 0:
                success_rate = self.success_count / max(1, self.episode_count)
                grasp_rate = self.grasp_count / max(1, self.episode_count)
                hit_rate = self.hit_count / max(1, self.episode_count)
                smooth_rate = self.smooth_movement_count / max(1, self.total_steps)
                
                print(f"🌊 Episode {self.episode_count}: "
                      f"Reward={self.episode_reward:.2f}, "
                      f"Length={self.episode_length}, "
                      f"Success={success_rate:.2%}, "
                      f"Grasp={grasp_rate:.2%}, "
                      f"Hit={hit_rate:.2%}, "
                      f"Smooth={smooth_rate:.2%}")
        
        return enhanced_obs, shaped_reward, terminated, truncated, info
    
    def get_observation_space(self):
        """Get the enhanced observation space"""
        return self.observation_space
    
    def get_info(self) -> Dict[str, Any]:
        """Get wrapper information"""
        return {
            "wrapper_type": "SmoothFrankaGolfWrapper",
            "episode_count": self.episode_count,
            "total_steps": self.total_steps,
            "best_reward": self.best_reward,
            "success_count": self.success_count,
            "grasp_count": self.grasp_count,
            "hit_count": self.hit_count,
            "smooth_movement_count": self.smooth_movement_count,
            "observation_space": self.observation_space.shape,
            "reward_weights": self.reward_weights.copy()
        }
