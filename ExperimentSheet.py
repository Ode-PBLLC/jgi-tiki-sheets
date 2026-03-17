from pydantic import BaseModel, Field, model_validator, field_validator, computed_field
from typing import List, Optional, Literal, Any
from datetime import datetime
import numpy as np
import yaml

class Cell(BaseModel):

    row: int
    column: int
    cell_coordinates: Any
    value: dict # numpy array or PIL Image array of the cell along with the cell perceived value
    cell_type: Literal["Food", "Regular", "WW", "WAT", "WAG", "MV", "RA"]

    class Config:
        extra = "forbid"

    @computed_field
    @property
    def col_name(self) -> str:
        with open('pipeline/table_structure/headers.yaml', 'r') as file:
            # Load all YAML documents in the file
            yaml_contents = list(yaml.safe_load_all(file))[0]

        col_headers = yaml_contents["column_headers"]
        return col_headers[self.column-1]




class Sheet(BaseModel):

    date: Optional[datetime|None] = Field(None, title="Date", description="The date of the sheet")
    time: Optional[Literal["Asubuhi", "Jioni", "NA"]] = Field("NA", title="Time", description="The time of the sheet")
    target: Optional[str] = Field(None, title="Target", description="The target of the sheet")
    b_rekordi: Optional[str] = Field(None, title="B Rekordi", description="The B Rekordi of the sheet")
    ramani: Optional[str] = Field(None, title="Ramani", description="The Ramani of the sheet")
    gps_namba: Optional[str] = Field(None, title="GPS NAMBA", description="The GPS NAMBA of the sheet")

    uvimbe: Optional[str] = Field(None, title="Uvimbe", description="The Uvimbe of the sheet")

    core_table_:Optional[List[Cell]] = Field(None, title="Core Table", description="The Core Table of the sheet")

    @property
    def core_table(self) -> Optional[List[Cell]]:
        # Additional operations can be performed here
        return self.core_table_

    @core_table.setter
    def core_table(self, value: Optional[List[Cell]]):
        # Additional operations can be performed here
        for cell in value:
            if cell.column in [12, 17] and cell.row == 1:
                if cell.value["marker_information"]["slash_detected"]:
                    if cell.column == 12:
                        self.time = "Asubuhi"
                    elif cell.column == 17:
                        self.time = "Jioni"
                    else:
                        self.time = "NA"  # Change this logic if there is a default.

        self.core_table_ = value

    class Config:
        extra = "forbid"

    @model_validator(mode="before")
    def validate_date(cls, values):
        if values:
            if values.get("tarehe"):
                date = values["tarehe"]
                try:
                    values["date"] = datetime.strptime(date, "%d-%m-%Y")
                    values.pop("tarehe")
                except ValueError:
                    raise ValueError("Date should be in the format DD-MM-YYYY")
        return values

    @model_validator(mode="before")
    def validate_am_pm(cls, values):
        if values:
            if values.get("time"):
                time = values["time"]
                if time in ["Asubuhi", "Jioni"]:
                    return values
                else: # Manually check for the slash in RxCy cells for Morning and Evening. This is secondary priority than LLM based information
                    if values.get("core_table"):
                        for cell in values["core_table"]:
                            if cell.column in [12,17] and cell.row == 1:
                                if cell.value["marker_information"]["slash_detected"]:
                                    if cell.column == 12:
                                        values["time"] = "Asubuhi"
                                    elif cell.column == 17:
                                        values["time"] = "Jioni"
                                    else:
                                        values["time"] = "NA"  # Change this logic if there is a default.
        return values
