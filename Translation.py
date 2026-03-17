from typing import List
import datetime

import cv2
import yaml
from datetime import datetime, timedelta
from ExperimentSheet import Sheet
from Transliteration import Transliteration
import json
import pandas as pd


def get_asubuhi_time(number, code): # Asubuhi is AM time.
    with open('pipeline/table_structure/headers.yaml', 'r') as file:
        # Load all YAML documents in the file
        yaml_contents = list(yaml.safe_load_all(file))[0]

    time_start = yaml_contents["left_time_start"][0]
    col_headers = yaml_contents["column_headers"]

    time_obj = datetime.strptime(time_start, "%H:%M")

    if code in ["","TZN"]:
        number = number -1

    if code in col_headers[:col_headers.index("")]:
        time_value = time_obj + timedelta(minutes=((number-2) * 15))
    else:
        time_value = time_obj + timedelta(minutes=((number-3) * 15))

    return time_value.time()


def get_jioni_time(number, code): # Jioni is PM time.
    with open('pipeline/table_structure/headers.yaml', 'r') as file:
        # Load all YAML documents in the file
        yaml_contents = list(yaml.safe_load_all(file))[0]

    time_start = yaml_contents["right_time_start"][0]
    col_headers = yaml_contents["column_headers"]

    time_obj = datetime.strptime(time_start, "%H:%M")

    if code in ["","TZN"]:
        number = number -1

    if code in col_headers[:col_headers.index("")]:
        time_value = time_obj + timedelta(minutes=((number-2) * 15))
    else:
        time_value = time_obj + timedelta(minutes=((number-3) * 15))

    return time_value.time()

class Translation:

    @staticmethod
    def time_periods(sheet: Sheet):

        def find_regions(cells):
            """
            Group consecutive row numbers in the same column into regions.
            Input: List of cells (cell objects have col_name and row attributes)
            Output: List of tuples (col_name, start_row, end_row)
            """
            if not cells:
                return []

            # Sort by column name and then row number
            sorted_cells = sorted(cells, key=lambda x: (x.col_name, x.row))

            regions = []
            current_col = None
            start_row = None
            prev_row = None

            for cell in sorted_cells:
                col, row = cell.col_name, cell.row

                # Start new region if:
                # 1. First entry
                # 2. Different column
                # 3. Non-consecutive row
                if (current_col is None or
                        col != current_col or
                        (prev_row is not None and row != prev_row + 1)):

                    # Save previous region if exists
                    if current_col is not None and start_row is not None:
                        regions.append((current_col, start_row, prev_row))

                    # Start new region
                    current_col = col
                    start_row = row

                prev_row = row

            # Add final region
            if current_col is not None and start_row is not None:
                regions.append((current_col, start_row, prev_row))

            return regions

        def process_data(filled_sheet):
            """Process the input data and return regions for each category."""
            core_table = filled_sheet.core_table

            data = {}
            data["highlighted"] = []
            data["dot"] = []
            data["slash"] = []
            data["horizontal_line"] = []

            for cell in core_table:

                if cell.column not in [18, 58, 57, 56, 55, 54, 53] and cell.row not in [-1, 0, 1, 2, 3]:

                    mean_color = cell.value["color_information"]["mean_color"]
                    if mean_color[0] < 240 or mean_color[1] < 240 and mean_color[2] < 240:
                        data["highlighted"].append(cell)
                    if cell.value["marker_information"]["dot_detected"]:
                        data["dot"].append(cell)
                    if cell.value["marker_information"]["slash_detected"]:
                        data["slash"].append(cell)
                    if cell.value["marker_information"]["horizontal_line_detected"]:
                        data["horizontal_line"].append(cell)

            results = {}

            # Process highlighted, dot, and slash categories
            for category in ['highlighted', 'dot', 'slash']:
                if category in data:
                    results[category] = find_regions(data[category])

            # Include horizontal_line data as is
            if 'horizontal_line' in data:
                results['horizontal_line'] = data['horizontal_line']

            return results

        result = process_data(sheet)

        return result

    @staticmethod
    def build_food_bout(sheet: Sheet) -> dict:

        response = {
            "FB_FOL_date": None,
            "FB_FOL_B_focal_AnimID":None,
            "FB_begin_feed_time": None,
            "FB_end_feed_time": None,
            "FB_duration": None,
            "FB_FPL_local_food_part": None,
            "FB_FL_local_food_name": None,
            "FB_FPL_local_food_part2": None, # Leave this field empty for now
            "FB_local_food_name2": None, # Leave this field empty for now
            "FB_local_food_part_written":None, # Leave this field empty for now
            "FB_local_food_name_written": None,
            "FB_update": None # Ignore this field for now.
        }

        return response

    @staticmethod
    def build_follow_row(sheet: Sheet) -> dict:

        response = {
            "FOL_date" : None,
            "FOL_B_AnimID" : None,
            "FOL_CL_community_id": None,
            "FOL_time_begin": None,
            "FOL_time_end": None,
            "FOL_flag_begin_in_nest": None,
            "FOL_flag_end_in_nest" : None,
            "FOL_duration" : None,
            "FOL_distance_traveled" : None,
            "FOL_am_observer_1" : None,
            "FOL_am_observer_2": None,
            "FOL_pm_observer_1": None,
            "FOL_pm_observer_2": None,
            "FOL_study_code_1": None,
            "FOL_study_code_2": None,
            "FOL_day": None,
            "FOL_month": None,
            "FOL_year": None,
            "FMP_OK": None,
            "Update" : None,
            "brecordnotes_in_db" : None
        }

        return response

    @staticmethod
    def build_follow_arrival(sheet: Sheet):

        response = {
            "FA_FOL_date": None,
            "FA_FOL_B_focal_AnimID": None,
            "FA_B_arr_AnimID": None,
            "FA_seq_num": None,
            "FA_type_of_certainty": None,
            "FA_type_of_nesting": None,
            "FA_type_of_cycle": None,
            "FA_time_start": None,
            "FA_time_end": None,
            "FA_duration_of_obs": None,
            "FA_update": None,
            "FA_data_source": None
        }

        result = Translation.time_periods(sheet)

        list_lines = []

        for category, regions in result.items():

            if category != "horizontal_line":

                for code, start, end in regions:

                    if code == "":
                        continue
                    response.update({
                        "FA_FOL_date": sheet.date,
                        "FA_FOL_B_focal_AnimID": sheet.target,
                        "FA_seq_num": 1,  # This logic should be changed when the meaning of the numbers are known
                        "FA_type_of_certainty": 1,
                        # This logic should be changed when the meaning of the numbers are known
                        "FA_type_of_nesting": 1,
                        # This logic should be changed when the meaning of the numbers are known
                        "FA_type_of_cycle": 1,  # This logic should be changed when the meaning of the numbers are known
                        "FA_data_source": "Tiki",
                        "FA_update": "4/24/18",
                        "FA_B_arr_AnimID": code
                    })

                    if sheet.time == "NA":
                        # print(f"{code}: {start} - {end}")
                        response.update({
                            "FA_time_start": start,
                            "FA_time_end": end,
                            "FA_duration_of_obs": end - start
                        })
                    elif sheet.time == "Asubuhi":
                        # print(f"{code}: {get_asubuhi_time(start, code)} - {get_asubuhi_time(end, code)}")
                        response.update({
                            "FA_time_start": str(get_asubuhi_time(start, code)),
                            "FA_time_end": str(get_asubuhi_time(end, code)),
                            "FA_duration_of_obs": str((get_asubuhi_time(end, code).hour * 60 + get_asubuhi_time(end, code).minute * 1) - (get_asubuhi_time(start, code).hour * 60 + get_asubuhi_time(start, code).minute * 1))
                        })
                    elif sheet.time == "Jioni":
                        # print(f"{code}: {get_jioni_time(start, code)} - {get_jioni_time(end, code)}")
                        response.update({
                            "FA_time_start": str(get_jioni_time(start, code)),
                            "FA_time_end": str(get_jioni_time(end, code)),
                            "FA_duration_of_obs": str((get_jioni_time(end, code).hour * 60 + get_jioni_time(end, code).minute * 1) - (get_jioni_time(start, code).hour * 60 + get_jioni_time(start, code).minute * 1))
                        })
                    list_lines.append(response.copy())
        return pd.DataFrame(list_lines)



if __name__ == "__main__":
    image = cv2.imread("pipeline/data/B-Rec T&Gs KK, 2016, January_page_5.png")
    transliteration = Transliteration(image)
    sheet = transliteration.describe_table()

    result = Translation.time_periods(sheet)

    for category, regions in result.items():
        if category != 'horizontal_line':
            print(f"\n{category.upper()} Regions:")
            for code, start, end in regions:
                if sheet.time == "NA":
                    print(f"{code}: {start} - {end}")
                elif sheet.time == "Asubuhi":
                    print(f"{code}: {get_asubuhi_time(start, code)} - {get_asubuhi_time(end, code)}")
                elif sheet.time == "Jioni":
                    print(f"{code}: {get_jioni_time(start, code)} - {get_jioni_time(end, code)}")
        else:  # Do a simple print for horizontal lines
            print(f"\n{category.upper()}")
            for cell in regions:
                print(
                    f"{cell.col_name} {cell.row} has line at {round(cell.value['marker_information']['position_hline'])} % from the top.")

    # follow_sheet = Translation.build_follow_arrival(sheet)
    # follow_sheet.to_csv("follow_arrival.csv", index=False)