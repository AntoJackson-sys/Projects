from PIL import Image, ImageDraw, ImageFont

# Perfect IEEE column size
width, height = 1200, 700
img = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(img)

# Fonts (balanced size)
try:
    title_font = ImageFont.truetype("timesbd.ttf", 32)
    header_font = ImageFont.truetype("timesbd.ttf", 24)
    text_font = ImageFont.truetype("times.ttf", 22)
    caption_font = ImageFont.truetype("times.ttf", 20)
except:
    title_font = header_font = text_font = caption_font = ImageFont.load_default()

# Title
draw.text((width//2 - 80, 20), "TABLE I", fill="black", font=title_font)
draw.text((width//2 - 350, 60), "METEOROLOGICAL FEATURES AND DESCRIPTIONS", fill="black", font=header_font)

# Data
headers = ["Feature Code", "Feature Name", "Description"]
rows = [
    ["APCP", "Total Precipitation", "Accumulated rainfall over a period (mm)"],
    ["LAND", "Land Surface Indicator", "Indicates land (1) or water (0)"],
    ["PRMSL", "Mean Sea Level Pressure", "Atmospheric pressure at sea level (hPa)"],
    ["TMP", "Temperature", "Air temperature (°C or Kelvin)"],
    ["UGRD", "Zonal Wind Component", "Wind in east-west direction"],
    ["VGRD", "Meridional Wind Component", "Wind in north-south direction"],
    ["RH", "Relative Humidity", "Moisture content in air (%)"]
]

# Layout
table_width = 1000
start_x = (width - table_width) // 2
start_y = 120

row_height = 60
col_widths = [220, 300, 480]

# Top line
draw.line((start_x, start_y, start_x + table_width, start_y), fill="black", width=3)

# Header
x = start_x
y = start_y + 10
for i, header in enumerate(headers):
    draw.text((x + 10, y), header, fill="black", font=header_font)
    x += col_widths[i]

# Header bottom line
draw.line((start_x, start_y + row_height, start_x + table_width, start_y + row_height), fill="black", width=3)

# Rows
y = start_y + row_height + 10
for row in rows:
    x = start_x
    for i, cell in enumerate(row):
        draw.text((x + 10, y), cell, fill="black", font=text_font)
        x += col_widths[i]
    y += row_height

# Bottom line
draw.line((start_x, y, start_x + table_width, y), fill="black", width=3)

# Caption
caption = "Table I: Meteorological features used for weather prediction."
draw.text((width//2 - 350, y + 30), caption, fill="black", font=caption_font)

# Save
img.save("ieee_table_final.jpg", quality=100)

print("✅ Perfect IEEE table saved as ieee_table_final.jpg")