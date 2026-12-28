//! Dropped items: vanilla's `minecraft:item` entity.

use glowberry_data::Aabb;
use glowberry_protocol::{item::ItemStack, packets::block::BlockPos};

use super::{
    physics::{self, BubbleContact, BubbleSurfaces, Terrain},
    saved::SavedFields,
};
use crate::{rng::Rng, world::chunk::MIN_Y};

/// Half the width of an item's box; it is 0.25 wide and 0.25 tall.
pub const HALF_WIDTH: f64 = 0.125;
pub const HEIGHT: f64 = 0.25;
/// Five minutes, after which an item despawns.
pub const LIFETIME: i16 = 6000;
/// A pickup delay that never runs out.
pub const NEVER_PICK_UP: i16 = 32767;
/// An age that never advances.
pub const NEVER_DESPAWN: i16 = -32768;
/// The delay on items blocks drop.
pub const BLOCK_DROP_DELAY: i16 = 10;
/// The delay on items players throw or drop on death.
pub const THROWN_DELAY: i16 = 40;

#[derive(Clone)]
pub struct DroppedItem {
    /// Network id, never reused.
    pub id: i32,
    pub uuid: u128,
    pub pos: [f64; 3],
    /// Blocks per tick.
    pub vel: [f64; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub stack: ItemStack,
    pub age: i16,
    pub pickup_delay: i16,
    pub on_ground: bool,
    /// Ticks since it was added to the world, as vanilla counts them.
    pub ticks: u32,
    pub thrower: Option<u128>,
    /// Only this player may pick it up.
    pub owner: Option<u128>,
    /// Gone, to be removed from the world at the end of the tick.
    pub removed: bool,
    pub sync: SyncState,
    pub saved: SavedFields,
}

/// What viewers were last told about an entity.
#[derive(Clone, Copy, Debug, Default)]
pub struct SyncState {
    /// Position the next relative move is measured from.
    pub base: [f64; 3],
    pub velocity: [f64; 3],
    pub on_ground: bool,
    /// Ticks since tracking began, for vanilla's update interval.
    pub ticks: u32,
    /// Moves sent since the last absolute position.
    pub since_teleport: u32,
    /// Something changed sharply (a bounce or a landing) and viewers should
    /// hear now rather than at the next interval.
    pub urgent: bool,
    /// The stack changed, so viewers need its entity data.
    pub stack_changed: bool,
}

impl DroppedItem {
    pub fn new(
        id: i32,
        uuid: u128,
        pos: [f64; 3],
        vel: [f64; 3],
        stack: ItemStack,
        rng: &mut Rng,
    ) -> Self {
        Self {
            id,
            uuid,
            pos,
            vel,
            yaw: rng.next_f32() * 360.0,
            pitch: 0.0,
            stack,
            age: 0,
            pickup_delay: 0,
            on_ground: false,
            ticks: 0,
            thrower: None,
            owner: None,
            removed: false,
            sync: SyncState {
                base: pos,
                velocity: vel,
                ..SyncState::default()
            },
            saved: SavedFields::default(),
        }
    }

    pub fn bbox(&self) -> Aabb {
        let [x, y, z] = self.pos;
        Aabb {
            min: [x - HALF_WIDTH, y, z - HALF_WIDTH],
            max: [x + HALF_WIDTH, y + HEIGHT, z + HALF_WIDTH],
        }
    }

    /// Whether it may merge with another item: alive, not fake, not about to
    /// despawn and not already a full stack.
    pub fn mergeable(&self) -> bool {
        !self.removed
            && self.pickup_delay != NEVER_PICK_UP
            && self.age != NEVER_DESPAWN
            && self.age < LIFETIME
            && self.stack.count() < i32::from(self.stack.max_stack_size())
    }

    /// Moves the item before block contacts, merging and ageing.
    /// Changing block positions makes the item look for stacks to merge with sooner.
    pub(super) fn move_for_tick(
        &mut self,
        terrain: &dyn Terrain,
        rng: &mut Rng,
    ) -> (bool, BubbleSurfaces) {
        self.ticks += 1;
        if self.stack.is_empty() || self.pos[1] < f64::from(MIN_Y - 64) {
            self.removed = true;
            return (false, BubbleSurfaces::new());
        }
        if self.pickup_delay > 0 && self.pickup_delay != NEVER_PICK_UP {
            self.pickup_delay -= 1;
        }
        let old_pos = self.pos;
        let old_vel = self.vel;

        match fluid_effect(terrain, self) {
            Some(effect) => {
                // Local patch (mc-gonyo): vanilla pushes every entity
                // with the fluid current (normalised flow * 0.014 in
                // water) on both sides. Items had drag and buoyancy
                // only, so the client predicted downstream drift while
                // the server kept the item still and each tracker sync
                // rolled it back.
                for axis in 0..3 {
                    self.vel[axis] += effect.flow[axis] * 0.014;
                }
                self.vel[0] *= effect.drag;
                self.vel[2] *= effect.drag;
                if effect.buoyant {
                    if self.vel[1] < f64::from(0.06f32) {
                        self.vel[1] += f64::from(5.0e-4f32);
                    }
                } else if !self.saved.no_gravity {
                    // Too shallow to float, but the current still pushes:
                    // the 0.1 depth gate is buoyancy's, not the push's.
                    self.vel[1] -= 0.04;
                }
            }
            None if !self.saved.no_gravity => self.vel[1] -= 0.04,
            None => {}
        }

        let bounds = terrain.border_bounds();
        let bbox = self.bbox();
        // The border acts like a solid block only within one block of its edge.
        let near_edge = [0, 2]
            .into_iter()
            .zip(bounds)
            .all(|(axis, [lo, hi])| self.pos[axis] > lo - 1. && self.pos[axis] < hi + 1.);
        let stuck = physics::is_stuck(terrain, &bbox);
        // A push from the border still lets the item land on the floor.
        if stuck || (near_edge && !physics::inside_border(bounds, &bbox, 1e-7)) {
            self.push_out(terrain, rng);
        }

        let resting = self.on_ground
            && self.vel[0] * self.vel[0] + self.vel[2] * self.vel[2] <= f64::from(1.0e-5f32)
            && (self.ticks as i64 + i64::from(self.id)) % 4 != 0;
        let bubbles = if resting && !stuck {
            BubbleContact::apply(terrain, self.bbox(), [0.0; 3], &mut self.vel[1]).surfaces
        } else if !resting {
            self.step(terrain, stuck)
        } else {
            BubbleSurfaces::new()
        };

        let change: f64 = (0..3).map(|i| (self.vel[i] - old_vel[i]).powi(2)).sum();
        if change > 0.01 {
            self.sync.urgent = true;
        }
        (
            (0..3).any(|i| old_pos[i].floor() != self.pos[i].floor()),
            bubbles,
        )
    }

    pub(super) fn age_after_tick(&mut self) {
        if !self.removed && self.age != NEVER_DESPAWN {
            self.age = self.age.saturating_add(1);
            self.removed = self.age >= LIFETIME;
        }
    }

    #[cfg(test)]
    fn tick(&mut self, terrain: &dyn Terrain, rng: &mut Rng) {
        self.move_for_tick(terrain, rng);
        self.age_after_tick();
    }

    /// Moves by the velocity, then applies friction and bounces.
    fn step(&mut self, terrain: &dyn Terrain, through_blocks: bool) -> BubbleSurfaces {
        let wanted = self.vel;
        let moved = if through_blocks {
            physics::Moved {
                delta: wanted,
                collided: [false; 3],
            }
        } else {
            physics::collide(terrain, &self.bbox(), wanted)
        };
        for i in 0..3 {
            self.pos[i] += moved.delta[i];
        }
        self.on_ground = moved.landed(wanted[1]);
        if moved.collided[0] {
            self.vel[0] = 0.0;
        }
        if moved.collided[2] {
            self.vel[2] = 0.0;
        }
        if moved.collided[1] {
            // Slime and beds bounce; everything else stops the fall.
            self.vel[1] = 0.0;
        }

        let bubbles = if through_blocks {
            BubbleSurfaces::new()
        } else {
            BubbleContact::apply(terrain, self.bbox(), moved.delta, &mut self.vel[1]).surfaces
        };
        let air = f64::from(0.98f32);
        let mut ground = air;
        if self.on_ground {
            let below = BlockPos::new(
                self.pos[0].floor() as i32,
                (self.pos[1] - f64::from(0.999999f32)).floor() as i32,
                self.pos[2].floor() as i32,
            );
            let friction = terrain.block(below).block().data().friction;
            ground = f64::from(0.98f32 * friction);
        }
        self.vel[0] *= ground;
        self.vel[1] *= air;
        self.vel[2] *= ground;
        if self.on_ground && self.vel[1] < 0.0 {
            self.vel[1] *= -0.5;
        }
        bubbles
    }

    /// Vanilla's way out of a block: a push along the nearest open side, or up.
    fn push_out(&mut self, terrain: &dyn Terrain, rng: &mut Rng) {
        let bbox = self.bbox();
        let centre = [self.pos[0], (bbox.min[1] + bbox.max[1]) / 2.0, self.pos[2]];
        let block = centre.map(|v| v.floor() as i32);
        let within = std::array::from_fn::<f64, 3, _>(|i| centre[i] - f64::from(block[i]));
        // North, south, west, east, up: (axis, positive).
        let sides = [(2, false), (2, true), (0, false), (0, true), (1, true)];
        let mut best = (1, true);
        let mut closest = f64::MAX;
        for (axis, positive) in sides {
            let mut neighbour = block;
            neighbour[axis] += if positive { 1 } else { -1 };
            let state = terrain.block(BlockPos::new(neighbour[0], neighbour[1], neighbour[2]));
            if physics::is_full_block(state) {
                continue;
            }
            let distance = if positive {
                1.0 - within[axis]
            } else {
                within[axis]
            };
            if distance < closest {
                closest = distance;
                best = (axis, positive);
            }
        }
        let speed = f64::from(rng.next_f32() * 0.2 + 0.1);
        let (axis, positive) = best;
        for v in &mut self.vel {
            *v *= 0.75;
        }
        self.vel[axis] = if positive { speed } else { -speed };
    }
}

/// What the fluid at the item's feet does to it this tick.
struct FluidEffect {
    drag: f64,
    /// Normalised current direction; zero when there is no slope.
    flow: [f64; 3],
    /// Deep enough to float rather than take gravity.
    buoyant: bool,
}

/// The fluid effect for an item standing in water or lava, if its feet
/// are under the surface. Lava's push is far weaker in vanilla; only
/// water carries items here.
fn fluid_effect(terrain: &dyn Terrain, item: &DroppedItem) -> Option<FluidEffect> {
    let [x, y, z] = item.pos;
    let pos = BlockPos::new(x.floor() as i32, y.floor() as i32, z.floor() as i32);
    let (surface, water) = physics::fluid_at(terrain, pos)?;
    // Local patch (mc-gonyo): fluid_at reports this block's own surface,
    // so an item rising through deep water crossed the 0.1 threshold at
    // every block boundary, took gravity, and sank back instead of
    // floating up. Same fluid above means fully submerged.
    let above = terrain
        .block(BlockPos::new(pos.x, pos.y + 1, pos.z))
        .data()
        .fluid;
    let submerged = if water {
        above.is_water()
    } else {
        above.is_lava()
    };
    if !submerged && surface <= y {
        return None;
    }
    let fluid = terrain.block(pos).data().fluid;
    let mut flow = [0.0; 3];
    if water {
        // Local patch (mc-gonyo): the slope is read from fluid heights
        // on every side, source blocks included. The earlier gradient
        // skipped sources and treated an empty neighbour as the item's
        // own amount, so items stalled in a channel's source block and
        // at lips over a drop while the client predicted the push.
        // An empty neighbour only slopes when lower water sits beneath
        // it; that water's surface, one block down, is the far height.
        let own = f64::from(fluid.amount()) / 9.0;
        let mut walled = false;
        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let side = BlockPos::new(pos.x + dx, pos.y, pos.z + dz);
            let side_state = terrain.block(side);
            let side_fluid = side_state.data().fluid;
            walled |= physics::is_full_block(side_state)
                || physics::is_full_block(terrain.block(BlockPos::new(side.x, side.y + 1, side.z)));
            let slope = if side_fluid.is_water() {
                own - f64::from(side_fluid.amount()) / 9.0
            } else if side_fluid.is_empty() && side_state.data().collision.boxes().is_empty() {
                let below = terrain
                    .block(BlockPos::new(side.x, side.y - 1, side.z))
                    .data()
                    .fluid;
                if below.is_water() {
                    own - (f64::from(below.amount()) / 9.0 - 8.0 / 9.0)
                } else {
                    continue;
                }
            } else {
                continue;
            };
            flow[0] += f64::from(dx) * slope;
            flow[2] += f64::from(dz) * slope;
        }
        let length = flow[0].hypot(flow[2]);
        if length > 0.0 {
            flow[0] /= length;
            flow[2] /= length;
        }
        if fluid.is_falling() && walled {
            // Falling water against a wall drags mostly downwards; the
            // horizontal push the client predicts is far weaker there.
            flow[1] = -6.0;
            let length = (flow[0] * flow[0] + flow[1] * flow[1] + flow[2] * flow[2]).sqrt();
            for axis in 0..3 {
                flow[axis] /= length;
            }
        }
    }
    Some(FluidEffect {
        drag: if water {
            f64::from(0.99f32)
        } else {
            f64::from(0.95f32)
        },
        flow,
        buoyant: submerged || surface - y > 0.1,
    })
}

#[cfg(test)]
mod tests {
    use glowberry_data::{ItemId, block};

    use super::*;
    use crate::entity::physics::tests::Grid;

    fn item(grid_y: f64, vel: [f64; 3]) -> DroppedItem {
        let stack = ItemStack::new(ItemId::from_name("minecraft:stone").unwrap(), 1, None);
        let mut rng = Rng::seeded(1);
        DroppedItem::new(1, 1, [0.5, grid_y, 0.5], vel, stack, &mut rng)
    }

    #[test]
    fn submerged_upward_column_moves_items_at_vanilla_speeds() {
        let mut grid = Grid::default();
        grid.0
            .insert((0, 100, 0), crate::block::bubble::column(false));
        grid.0.insert((0, 101, 0), block::WATER);
        let mut entity = item(100.2, [0.0; 3]);
        let mut rng = Rng::seeded(1);
        for (height, speed) in [
            (100.200500000, 0.059290001),
            (100.260290001, 0.117394203),
            (100.377684205, 0.173846323),
        ] {
            entity.tick(&grid, &mut rng);
            assert!((entity.pos[1] - height).abs() < 1.0e-9);
            assert!((entity.vel[1] - speed).abs() < 1.0e-9);
        }
    }

    #[test]
    fn falls_with_vanilla_gravity_and_drag() {
        // In the air, each tick adds -0.04 then keeps 98% of the speed.
        let grid = Grid::default();
        let mut entity = item(100.0, [0.0, 0.2, 0.0]);
        let mut rng = Rng::seeded(1);
        let mut expected_y = 100.0;
        let mut expected_vy = 0.2;
        for _ in 0..10 {
            entity.tick(&grid, &mut rng);
            expected_vy -= 0.04;
            expected_y += expected_vy;
            expected_vy *= f64::from(0.98f32);
            assert!((entity.pos[1] - expected_y).abs() < 1e-12);
            assert!((entity.vel[1] - expected_vy).abs() < 1e-12);
        }
    }

    #[test]
    fn slides_to_a_stop_with_block_friction() {
        // On stone (friction 0.6) horizontal speed falls by 0.6 * 0.98 a tick.
        let grid = Grid::floor(block::STONE, 63);
        let mut entity = item(64.0, [0.1, 0.0, 0.0]);
        entity.on_ground = true;
        let mut rng = Rng::seeded(1);
        entity.tick(&grid, &mut rng);
        assert!(entity.on_ground);
        assert_eq!(entity.pos[1], 64.0);
        assert!((entity.vel[0] - 0.1 * f64::from(0.98f32 * 0.6)).abs() < 1e-9);
        // Ice keeps far more of it.
        let ice = Grid::floor(block::ICE, 63);
        let mut entity = item(64.0, [0.1, 0.0, 0.0]);
        entity.on_ground = true;
        entity.tick(&ice, &mut rng);
        assert!((entity.vel[0] - 0.1 * f64::from(0.98f32 * 0.98)).abs() < 1e-9);
    }

    #[test]
    fn flowing_water_pushes_items_downstream() {
        // A channel floor with water shallowing towards +x: the current
        // should carry a floating item downstream, as vanilla's fluid
        // pushing does on both sides. Without it the client (which
        // simulates the push locally) and the server disagree and the
        // item snaps back at every tracker sync.
        let mut grid = Grid::floor(block::STONE, 63);
        for (x, level) in [(-1, "0"), (0, "1"), (1, "2"), (2, "3")] {
            let state = block::WATER.with_str("level", level).unwrap();
            grid.0.insert((x, 64, 0), state);
        }
        let mut entity = item(64.2, [0.0; 3]);
        let mut rng = Rng::seeded(1);
        for _ in 0..20 {
            entity.tick(&grid, &mut rng);
        }
        assert!(
            entity.vel[0] > 0.05,
            "expected downstream velocity, got {:?}",
            entity.vel
        );
        assert!(entity.pos[0] > 0.8, "expected drift, got {:?}", entity.pos);
    }

    #[test]
    fn source_water_pushes_items_downstream() {
        // Vanilla's getFlow has no source exclusion: an item dropped in
        // the source block at the head of a channel is carried out of it.
        // The first local patch skipped sources, so items sat in the
        // source while the client predicted the push.
        let mut grid = Grid::floor(block::STONE, 63);
        for (x, level) in [(0, "0"), (1, "1"), (2, "2"), (3, "3")] {
            let state = block::WATER.with_str("level", level).unwrap();
            grid.0.insert((x, 64, 0), state);
        }
        let mut entity = item(64.2, [0.0; 3]);
        let mut rng = Rng::seeded(1);
        for _ in 0..20 {
            entity.tick(&grid, &mut rng);
        }
        assert!(
            entity.vel[0] > 0.05,
            "expected downstream velocity, got {:?}",
            entity.vel
        );
        assert!(entity.pos[0] > 0.8, "expected drift, got {:?}", entity.pos);
    }

    #[test]
    fn water_pushes_items_towards_a_drop() {
        // At a lip where the neighbour cell is air over lower water,
        // vanilla's getFlow still gradients towards the drop. Treating
        // the empty neighbour as the item's own amount gave no push, so
        // items stalled at waterfall lips and channel ends over a fall.
        let mut grid = Grid::floor(block::STONE, 60);
        grid.0.insert((0, 64, 0), block::WATER);
        grid.0.insert((0, 63, 0), block::STONE);
        grid.0.insert((1, 63, 0), block::WATER);
        grid.0.insert((1, 62, 0), block::WATER);
        let mut entity = item(64.2, [0.0; 3]);
        let mut rng = Rng::seeded(1);
        for _ in 0..10 {
            entity.tick(&grid, &mut rng);
        }
        assert!(
            entity.vel[0] > 0.02,
            "expected push towards the drop, got {:?}",
            entity.vel
        );
    }

    #[test]
    fn shallow_stream_end_still_pushes_items() {
        // The last, shallowest block of a stream (level 7) is below the
        // 0.1 buoyancy threshold for an item resting on the floor, but
        // vanilla still applies fluid pushing there.
        let mut grid = Grid::floor(block::STONE, 63);
        for (x, level) in [(-1, "6"), (0, "7")] {
            let state = block::WATER.with_str("level", level).unwrap();
            grid.0.insert((x, 64, 0), state);
        }
        // Beyond +x the stream would continue onto a drop, so the flow
        // gradient points downstream even at this depth.
        grid.0.insert((1, 63, 0), block::WATER);
        let mut entity = item(64.05, [0.0; 3]);
        let mut rng = Rng::seeded(1);
        for _ in 0..20 {
            entity.tick(&grid, &mut rng);
        }
        assert!(
            entity.vel[0] > 0.01,
            "expected shallow push, got {:?}",
            entity.vel
        );
    }

    #[test]
    fn floats_up_in_deep_water() {
        let mut grid = Grid::floor(block::STONE, 60);
        for y in 61..=64 {
            grid.0.insert((0, y, 0), block::WATER);
        }
        let mut entity = item(61.2, [0.0; 3]);
        let mut rng = Rng::seeded(1);
        for _ in 0..200 {
            entity.tick(&grid, &mut rng);
        }
        assert!(
            entity.pos[1] > 63.0,
            "expected float up, got {:?}",
            entity.pos
        );
    }

    #[test]
    fn despawns_after_five_minutes() {
        let grid = Grid::floor(block::STONE, 63);
        let mut entity = item(64.0, [0.0; 3]);
        let mut rng = Rng::seeded(1);
        for _ in 0..5999 {
            entity.tick(&grid, &mut rng);
        }
        assert!(!entity.removed);
        entity.tick(&grid, &mut rng);
        assert!(entity.removed);
    }
}
