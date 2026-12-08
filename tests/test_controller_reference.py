from __future__ import annotations

import unittest

from formation import (
    ControllerReferenceBuilder,
    FormationGuide,
    GuideSample,
    MPCConfig,
    RobotState,
)


class ControllerReferenceBuilderTest(unittest.TestCase):
    def test_replan_starts_at_state_and_finishes_at_optimized_slots(self) -> None:
        guide = FormationGuide(formation_name="test", guide_samples=[
            GuideSample((0.0, 0.0), 0.0, [(0.0, 0.0), (0.0, 0.5)]),
            GuideSample((0.1, 0.0), 0.0, [(0.1, 0.0), (0.1, 0.5)]),
        ])
        states = [RobotState(-1.0, 0.0, 0.0), RobotState(-1.0, 0.5, 0.0)]
        config = MPCConfig(dt=0.2, v_max=0.8)
        ref = ControllerReferenceBuilder(config).build(guide, current_states=states)
        for trajectory, state, target in zip(ref.robot_trajectories, states, guide.guide_samples[-1].robot_points_xy):
            self.assertEqual(trajectory.samples[0].position_xy, state.position_xy)
            self.assertAlmostEqual(trajectory.samples[-1].position_xy[0], target[0])
            self.assertAlmostEqual(trajectory.samples[-1].position_xy[1], target[1])
            for a, b in zip(trajectory.samples, trajectory.samples[1:]):
                self.assertLessEqual(((a.position_xy[0] - b.position_xy[0])**2 +
                                      (a.position_xy[1] - b.position_xy[1])**2)**0.5,
                                     config.v_max * config.dt + 1e-9)

    def test_single_point_and_zero_nominal_speed(self) -> None:
        guide = FormationGuide(formation_name="hold", guide_samples=[
            GuideSample((0.0, 0.0), 0.0, [(0.0, 0.0)])])
        builder = ControllerReferenceBuilder()
        ref = builder.build(guide, nominal_speed=0.0, current_states=[RobotState(-0.2, 0.0, 0.0)])
        self.assertEqual(ref.robot_trajectories[0].samples[-1].position_xy, (0.0, 0.0))
        self.assertEqual(builder.build(guide).sample_count, 1)
        with self.assertRaises(ValueError):
            builder.build(guide, nominal_speed=-1.0, current_states=[RobotState(0.0, 0.0, 0.0)])

    def test_builds_per_robot_reference_trajectories(self) -> None:
        guide = FormationGuide(
            formation_name="square",
            guide_samples=[
                GuideSample(center_xy=(0.0, 0.0), heading_rad=0.0, robot_points_xy=[(-0.3, -0.3), (0.3, 0.3)]),
                GuideSample(center_xy=(0.2, 0.0), heading_rad=0.0, robot_points_xy=[(-0.1, -0.3), (0.5, 0.3)]),
                GuideSample(center_xy=(0.4, 0.0), heading_rad=0.0, robot_points_xy=[(0.1, -0.3), (0.7, 0.3)]),
            ],
            transition_alphas=[1.0, 1.0, 1.0],
        )
        config = MPCConfig(dt=0.2, horizon_steps=2, v_max=2.0, omega_max=2.0)

        controller_reference = ControllerReferenceBuilder(config).build(guide)

        self.assertEqual(controller_reference.robot_count, 2)
        for k, sample in enumerate(guide.guide_samples):
            for robot, point in enumerate(sample.robot_points_xy):
                self.assertEqual(controller_reference.robot_trajectories[robot].samples[k].position_xy, point)
        self.assertEqual(controller_reference.sample_count, 3)
        self.assertEqual(controller_reference.transition_alphas, [1.0, 1.0, 1.0])
        self.assertEqual(controller_reference.robot_trajectories[0].sample_count, 3)
        self.assertAlmostEqual(controller_reference.robot_trajectories[0].samples[0].v_ref, 1.0)  # raw=1.0 < clip=1.1, not clipped
        self.assertAlmostEqual(controller_reference.robot_trajectories[0].samples[0].omega_ref, 0.0)

    def test_turning_guide_produces_nonzero_omega_reference(self) -> None:
        guide = FormationGuide(
            formation_name="turn",
            guide_samples=[
                GuideSample(center_xy=(0.0, 0.0), heading_rad=0.0, robot_points_xy=[(0.0, 0.0)]),
                GuideSample(center_xy=(0.1, 0.0), heading_rad=0.2, robot_points_xy=[(0.1, 0.0)]),
                GuideSample(center_xy=(0.2, 0.05), heading_rad=0.4, robot_points_xy=[(0.2, 0.05)]),
            ],
            transition_alphas=[0.0, 0.5, 1.0],
            switched=True,
        )
        config = MPCConfig(dt=0.1, horizon_steps=2, v_max=2.0, omega_max=5.0)

        controller_reference = ControllerReferenceBuilder(config).build(guide)

        self.assertEqual(controller_reference.transition_alphas, [0.0, 0.5, 1.0])
        self.assertGreater(abs(controller_reference.robot_trajectories[0].samples[0].omega_ref), 0.0)

    def test_clips_reference_inputs_to_limits(self) -> None:
        guide = FormationGuide(
            formation_name="fast",
            guide_samples=[
                GuideSample(center_xy=(0.0, 0.0), heading_rad=0.0, robot_points_xy=[(0.0, 0.0)]),
                GuideSample(center_xy=(1.0, 0.0), heading_rad=0.0, robot_points_xy=[(1.0, 0.0)]),
                GuideSample(center_xy=(1.0, 1.0), heading_rad=1.57, robot_points_xy=[(1.0, 1.0)]),
            ],
            transition_alphas=[1.0] * 3,
        )
        config = MPCConfig(dt=1.0, horizon_steps=2, v_max=0.4, omega_max=0.2)

        controller_reference = ControllerReferenceBuilder(config).build(guide)
        sample = controller_reference.robot_trajectories[0].samples[0]

        # v_ref: robot moves 1 m/s, clipped by ρ_v=0.55 → 0.22
        self.assertAlmostEqual(sample.v_ref, 0.22)
        # omega_ref: heading turns 1.57 rad/s, clipped by ρ_ω=0.75 → 0.15
        self.assertAlmostEqual(sample.omega_ref, 0.15)


if __name__ == "__main__":
    unittest.main()
