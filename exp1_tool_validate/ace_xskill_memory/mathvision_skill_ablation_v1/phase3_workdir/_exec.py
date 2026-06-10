# Calculating the area using the derived dimensions
width_total = 11
height_total = 6
bottom_edge = 8
right_edge_segment = 4

# Method 1: Split into two rectangles
# Rectangle 1 (Left part): width 8, height 6
area_rect1 = 8 * 6
# Rectangle 2 (Top Right part): width (11-8), height 4
width_rect2 = width_total - bottom_edge
height_rect2 = right_edge_segment
area_rect2 = width_rect2 * height_rect2
total_area_method1 = area_rect1 + area_rect2

# Method 2: Subtraction
# Full rectangle area
full_area = width_total * height_total
# Missing corner dimensions
missing_width = width_total - bottom_edge
missing_height = height_total - right_edge_segment
missing_area = missing_width * missing_height
total_area_method2 = full_area - missing_area

print(f"Area Method 1: {total_area_method1}")
print(f"Area Method 2: {total_area_method2}")
