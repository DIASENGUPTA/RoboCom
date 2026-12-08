from typing import List, Optional, Dict
from dataclasses import dataclass


@dataclass
class Point3D:
    x: float
    y: float
    z: float

@dataclass
class Euler:
    x: float
    y: float
    z: float

@dataclass
class Dimensions:
    width: float
    length: float
    height: float

@dataclass
class Wall:
    id: str
    start_point: Point3D
    end_point: Point3D
    height: float
    thickness: float = 0.1
    material: str = "drywall"

@dataclass
class Window:
    id: str
    wall_id: str
    position_on_wall: float
    width: float
    height: float
    sill_height: float
    window_type: str = "standard"
    window_material: str = "standard"

@dataclass
class Door:
    id: str
    wall_id: str
    position_on_wall: float
    width: float
    height: float
    door_type: str = "standard"
    opens_inward: bool = True
    opening: bool = False
    door_material: str = "standard"
    
@dataclass
class Object:
    id: str
    room_id: str
    type: str
    description: str
    position: Point3D
    rotation: Euler
    dimensions: Dimensions
    source: str
    source_id: str
    place_id: str
    place_guidance: str = "Standard placement for the object"
    placement_constraints: List[Dict] = None
    mass: float = 1.0
    pbr_parameters: Dict = None

@dataclass
class Room:
    id: str
    room_type: str
    position: Point3D
    dimensions: Dimensions
    walls: List[Wall]
    doors: List[Door]
    objects: List[Object]
    windows: List[Window]
    floor_material: str = "hardwood"
    ceiling_height: float = 2.7

@dataclass
class FloorPlan:
    id: str
    rooms: List[Room]
    total_area: float
    building_style: str
    description: str
    created_from_text: str 
    policy_analysis: Dict = None