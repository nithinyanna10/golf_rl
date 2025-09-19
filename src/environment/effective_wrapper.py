"""
Effective Environment Wrapper for Franka Golf RL
Battle-tested recipe for reliable grasping (Stage-A)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Any, Optional
import math

from .observation_parser import ObservationParser

class EffectiveFrankaGolfWrapper(gym.Wrapper):
    """
    Effective wrapper with battle-tested settings for reliable grasping:
    - Proper action scaling (far/near)
    - Gripper hysteresis and latching
    - Stage-A rewards for grasp skill
    - Early termination on successful grasp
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
        
        # Action scaling parameters (crucial for grasping)
        self.POS_FAR = 0.06    # m/step when far from grip (> 8 cm)
        self.POS_NEAR = 0.015  # m/step when near grip (<= 8 cm)
        self.ROT_SCALE = 0.06  # rad/step
        self.DIST_NEAR = 0.08  # 8 cm threshold
        
        # Gripper state tracking
        self.gripper_state = 1.0  # 1.0 = open, -1.0 = closed
        self.grasp_latch_steps = 0  # Steps to keep gripper closed after contact
        self.lift_bias_steps = 0    # Steps to apply lift bias after grasp
        self.consecutive_grasp_steps = 0  # Consecutive steps with successful grasp
        
        # Performance tracking
        self.best_reward = -float('inf')
        self.success_count = 0
        self.grasp_count = 0
        self.hit_count = 0
        
        # Movement tracking
        self.last_ee_pos = None
        self.last_gripper_state = 1.0
        
        # Update observation space
        self._update_observation_space()
        
        print(f"🎯 Effective Franka Golf Wrapper initialized (Stage-A: Grasp)")
        print(f"📊 Observation space: {self.observation_space.shape}")
        print(f"🎮 Action space: {self.action_space.shape}")
        print(f"⚙️ Action scaling: Far={self.POS_FAR}m, Near={self.POS_NEAR}m")
    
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
        # - Grasp tracking (3)
        enhanced_features = 4 + 4 + 3 + 6 + 3 + 3
        
        total_obs_dim = base_obs_dim + enhanced_features
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_obs_dim,),
            dtype=np.float32
        )
    
    def _scale_action(self, action: np.ndarray, ee_pos: np.ndarray, grip_pos: np.ndarray) -> np.ndarray:
        """Scale action based on distance to grip (crucial for grasping)"""
        
        # Calculate distance to grip
        d = np.linalg.norm(ee_pos - grip_pos)
        
        # Choose position scale based on distance
        pos_scale = self.POS_NEAR if d <= self.DIST_NEAR else self.POS_FAR
        
        # Scale the action
        out = action.copy()
        out[0:3] *= pos_scale  # Position actions
        out[3:6] *= self.ROT_SCALE  # Rotation actions
        
        # Gripper logic with hysteresis
        gripper_intent = action[6]
        if gripper_intent > 0.2:
            self.gripper_state = 1.0  # Open
        elif gripper_intent < -0.2:
            self.gripper_state = -1.0  # Close
        # Else keep previous state (hysteresis)
        
        # Apply gripper latch if needed
        if self.grasp_latch_steps > 0:
            self.gripper_state = -1.0  # Keep closed
            self.grasp_latch_steps -= 1
        
        out[6] = self.gripper_state
        
        return out
    
    def _preprocess_observation(self, obs: np.ndarray) -> np.ndarray:
        """Enhanced observation preprocessing with grasp tracking"""
        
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
        
        # Calculate grasp-related features
        current_velocity = np.linalg.norm(joint_velocities[:7])
        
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
            float(self.episode_length / 300.0),  # Episode progress (300 step limit)
            
            # Grasp tracking
            float(self.gripper_state),  # Current gripper state
            float(self.grasp_latch_steps / 30.0),  # Latch progress
            float(self.consecutive_grasp_steps / 30.0),  # Consecutive grasp progress
        ]
        
        # Update tracking
        self.last_ee_pos = ee_pos.copy()
        self.last_gripper_state = self.gripper_state
        
        # Normalize enhanced features
        enhanced_features = np.array(enhanced_features, dtype=np.float32)
        
        # Clip extreme values
        enhanced_features = np.clip(enhanced_features, -10.0, 10.0)
        
        # Concatenate with original observation
        enhanced_obs = np.concatenate([obs, enhanced_features])
        
        return enhanced_obs
    
    def _apply_stage_a_rewards(self, reward: float, obs: np.ndarray, info: Dict) -> float:
        """Stage-A rewards: minimal extra shaping for grasp skill"""
        
        parsed = self.parser.parse(obs)
        distances = self.parser.get_distances(obs)
        progress = self.parser.get_task_progress(obs)
        
        # Get joint velocities for smoothness penalty
        joint_velocities = obs[9:18]
        joint_vel_magnitude = np.linalg.norm(joint_velocities[:7])
        
        # Calculate grasp-related metrics
        d = distances['ee_to_club']  # Distance to grip
        
        # Orientation alignment (simplified - using Z-axis alignment)
        ee_pos = parsed.joint_positions[:3]
        club_pos = parsed.club_position
        if np.linalg.norm(ee_pos - club_pos) < 0.2:  # Only when close
            align = 0.5  # Simplified alignment score
        else:
            align = 0.0
        
        # Contact detection (simplified)
        contact = 1.0 if progress['is_grasped'] else 0.0
        
        # Grasp detection
        grasped = 1.0 if progress['is_grasped'] else 0.0
        
        # Lift detection (simplified)
        lifted = 1.0 if (grasped and club_pos[2] > 0.03) else 0.0
        
        # Stage-A reward formula (bounded by VecNormalize clip_reward=10)
        r_stage_a = (
            1.5 * (1.0 / (1e-3 + d))     # Distance attractor
            + 0.2 * align                 # Orientation alignment
            + 0.5 * contact               # Both-finger contact
            + 1.0 * grasped               # Binary grasp
            + 0.5 * lifted                # Lifted a bit
            - 0.0001 * joint_vel_magnitude  # Smoothness
        )
        
        # Update consecutive grasp tracking
        if grasped:
            self.consecutive_grasp_steps += 1
        else:
            self.consecutive_grasp_steps = 0
        
        # Check for grasp latch trigger
        if contact and self.grasp_latch_steps == 0:
            self.grasp_latch_steps = 30  # Keep closed for 30 steps
        
        return reward + r_stage_a
    
    def reset(self, **kwargs):
        """Reset environment and wrapper state"""
        
        obs, info = self.env.reset(**kwargs)
        
        # Reset episode state
        self.episode_reward = 0.0
        self.episode_length = 0
        self.consecutive_grasp_steps = 0
        
        # Reset gripper state
        self.gripper_state = 1.0
        self.grasp_latch_steps = 0
        self.lift_bias_steps = 0
        
        # Reset movement tracking
        self.last_ee_pos = None
        self.last_gripper_state = 1.0
        
        # Preprocess observation
        enhanced_obs = self._preprocess_observation(obs)
        
        return enhanced_obs, info
    
    def step(self, action):
        """Take step with effective action scaling and Stage-A rewards"""
        
        # Get current positions for action scaling
        obs_components = self.parser.parse(self.last_obs if hasattr(self, 'last_obs') else np.zeros(31))
        ee_pos = obs_components.joint_positions[:3]
        club_pos = obs_components.club_position
        
        # Scale action based on distance to grip
        scaled_action = self._scale_action(action, ee_pos, club_pos)
        
        # Apply lift bias if recently grasped
        if self.lift_bias_steps > 0:
            scaled_action[2] += 0.015  # Add upward bias
            self.lift_bias_steps -= 1
        
        # Take step with scaled action
        obs, reward, terminated, truncated, info = self.env.step(scaled_action)
        
        # Store observation for next step
        self.last_obs = obs.copy()
        
        # Update episode tracking
        self.episode_reward += reward
        self.episode_length += 1
        self.total_steps += 1
        
        # Apply Stage-A reward shaping
        shaped_reward = self._apply_stage_a_rewards(reward, obs, info)
        
        # Preprocess observation
        enhanced_obs = self._preprocess_observation(obs)
        
        # Update best reward
        if shaped_reward > self.best_reward:
            self.best_reward = shaped_reward
        
        # Early termination for Stage-A: success when grasped for 30 consecutive steps
        if self.consecutive_grasp_steps >= 30:
            terminated = True
            info['success'] = True
            self.success_count += 1
        
        # Time limit: 300 steps (shorter episodes)
        if self.episode_length >= 300:
            truncated = True
        
        # Episode end handling
        if terminated or truncated:
            self.episode_count += 1
            
            # Log episode statistics
            if self.episode_count % 10 == 0:
                success_rate = self.success_count / max(1, self.episode_count)
                grasp_rate = self.grasp_count / max(1, self.episode_count)
                hit_rate = self.hit_count / max(1, self.episode_count)
                
                print(f"🎯 Episode {self.episode_count}: "
                      f"Reward={self.episode_reward:.2f}, "
                      f"Length={self.episode_length}, "
                      f"Success={success_rate:.2%}, "
                      f"Grasp={grasp_rate:.2%}, "
                      f"Hit={hit_rate:.2%}")
        
        return enhanced_obs, shaped_reward, terminated, truncated, info
    
    def get_observation_space(self):
        """Get the enhanced observation space"""
        return self.observation_space
    
    def get_info(self) -> Dict[str, Any]:
        """Get wrapper information"""
        return {
            "wrapper_type": "EffectiveFrankaGolfWrapper",
            "episode_count": self.episode_count,
            "total_steps": self.total_steps,
            "best_reward": self.best_reward,
            "success_count": self.success_count,
            "grasp_count": self.grasp_count,
            "hit_count": self.hit_count,
            "observation_space": self.observation_space.shape,
            "action_scaling": {
                "pos_far": self.POS_FAR,
                "pos_near": self.POS_NEAR,
                "rot_scale": self.ROT_SCALE,
                "dist_near": self.DIST_NEAR
            }
        }
