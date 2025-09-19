"""
Observation parser for Franka Golf environment
Parses the 31-dimensional observation space into meaningful components
"""

import numpy as np
from typing import Dict, Tuple, NamedTuple
from dataclasses import dataclass

@dataclass
class ObservationComponents:
    """Structured observation components"""
    joint_positions: np.ndarray  # [9] - 7-DOF arm + 2 gripper joints
    joint_velocities: np.ndarray  # [9] - 7-DOF arm + 2 gripper joints
    ball_position: np.ndarray     # [3] - (x, y, z)
    club_position: np.ndarray     # [3] - (x, y, z)
    club_orientation: np.ndarray  # [4] - quaternion (w, x, y, z)
    hole_position: np.ndarray     # [3] - (x, y, z)

class ObservationParser:
    """Parser for Franka Golf environment observations"""
    
    def __init__(self):
        self.expected_dim = 31
        
    def parse(self, observation: np.ndarray) -> ObservationComponents:
        """
        Parse 31-dimensional observation into structured components
        
        Args:
            observation: Raw observation array of shape (31,)
            
        Returns:
            ObservationComponents object with parsed components
        """
        if observation.shape != (self.expected_dim,):
            raise ValueError(f"Expected observation shape ({self.expected_dim},), got {observation.shape}")
        
        return ObservationComponents(
            joint_positions=observation[0:9],      # [0-8]
            joint_velocities=observation[9:18],    # [9-17]
            ball_position=observation[18:21],      # [18-20]
            club_position=observation[21:24],      # [21-23]
            club_orientation=observation[24:28],   # [24-27]
            hole_position=observation[28:31]       # [28-30]
        )
    
    def get_distances(self, observation: np.ndarray) -> Dict[str, float]:
        """
        Calculate key distances from observation
        
        Args:
            observation: Raw observation array
            
        Returns:
            Dictionary of key distances
        """
        obs = self.parse(observation)
        
        return {
            'ee_to_club': np.linalg.norm(obs.joint_positions[:3] - obs.club_position),
            'ball_to_hole': np.linalg.norm(obs.ball_position - obs.hole_position),
            'club_to_ball': np.linalg.norm(obs.club_position - obs.ball_position),
            'ee_to_ball': np.linalg.norm(obs.joint_positions[:3] - obs.ball_position)
        }
    
    def get_angles(self, observation: np.ndarray) -> Dict[str, float]:
        """
        Calculate key angles from observation
        
        Args:
            observation: Raw observation array
            
        Returns:
            Dictionary of key angles
        """
        obs = self.parse(observation)
        
        # Calculate angle between end-effector and club orientation
        ee_pos = obs.joint_positions[:3]
        club_pos = obs.club_position
        club_quat = obs.club_orientation
        
        # Convert quaternion to rotation matrix and extract forward direction
        # This is a simplified version - in practice you'd use proper quaternion math
        forward_vec = np.array([1, 0, 0])  # Simplified
        
        return {
            'ee_club_angle': np.arccos(np.clip(
                np.dot(ee_pos - club_pos, forward_vec) / 
                (np.linalg.norm(ee_pos - club_pos) * np.linalg.norm(forward_vec)), -1, 1
            ))
        }
    
    def is_grasped(self, observation: np.ndarray, threshold: float = 0.1) -> bool:
        """
        Check if club is grasped based on distance to end-effector
        
        Args:
            observation: Raw observation array
            threshold: Distance threshold for grasp detection
            
        Returns:
            True if club appears to be grasped
        """
        distances = self.get_distances(observation)
        return distances['ee_to_club'] < threshold
    
    def get_task_progress(self, observation: np.ndarray) -> Dict[str, float]:
        """
        Calculate task progress indicators
        
        Args:
            observation: Raw observation array
            
        Returns:
            Dictionary of progress indicators (0-1)
        """
        obs = self.parse(observation)
        distances = self.get_distances(observation)
        
        # Normalize distances to 0-1 progress indicators
        # These are rough estimates and would need tuning
        max_ee_club_dist = 1.0  # Maximum expected distance
        max_ball_hole_dist = 2.0  # Maximum expected distance
        
        return {
            'grasp_progress': max(0, 1 - distances['ee_to_club'] / max_ee_club_dist),
            'ball_progress': max(0, 1 - distances['ball_to_hole'] / max_ball_hole_dist),
            'is_grasped': float(self.is_grasped(observation)),
            'ball_in_hole': float(distances['ball_to_hole'] < 0.06)  # Competition threshold
        }
    
    def print_observation_summary(self, observation: np.ndarray):
        """
        Print a human-readable summary of the observation
        
        Args:
            observation: Raw observation array
        """
        obs = self.parse(observation)
        distances = self.get_distances(observation)
        progress = self.get_task_progress(observation)
        
        print("=== Observation Summary ===")
        print(f"Joint Positions: {obs.joint_positions}")
        print(f"Joint Velocities: {obs.joint_velocities}")
        print(f"Ball Position: {obs.ball_position}")
        print(f"Club Position: {obs.club_position}")
        print(f"Club Orientation: {obs.club_orientation}")
        print(f"Hole Position: {obs.hole_position}")
        print("\n=== Key Distances ===")
        for key, value in distances.items():
            print(f"{key}: {value:.4f}")
        print("\n=== Task Progress ===")
        for key, value in progress.items():
            print(f"{key}: {value:.4f}")
        print("=" * 30)

# Example usage
if __name__ == "__main__":
    # Test with a sample observation
    parser = ObservationParser()
    
    # Create a dummy observation for testing
    dummy_obs = np.random.randn(31)
    parser.print_observation_summary(dummy_obs)
