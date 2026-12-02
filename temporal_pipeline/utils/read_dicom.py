import pydicom
import os


def read_dicom_name(file_path):
    """
    Reads and prints all fields from a DICOM file.
    :param file_path: Path to the DICOM file.
    """

    dicom_data = pydicom.dcmread(file_path)

    # List of tags related to image data
    image_related_tags = [
        (0x7FE0, 0x0010),  # Pixel Data
        (0x0028, 0x0004),  # Photometric Interpretation
        (0x0028, 0x0010),  # Rows
        (0x0028, 0x0011),  # Columns
        (0x0028, 0x0100),  # Bits Allocated
        (0x0028, 0x0101),  # Bits Stored
        (0x0028, 0x0102),  # High Bit
        (0x0028, 0x0103),  # Pixel Representation
    ]

    # Print non-image fields
    for elem in dicom_data:
        if elem.tag not in image_related_tags:
            print(f"{elem.name}: {elem.value}")

    # Print patient name separately
    # for attr in dicom_data.dir():
    #     value = getattr(dicom_data, attr, None)  # Get the value safely
    #     print(f"{attr}")

    # if hasattr(dicom_data, 'StudyID'):
    #     print(f"Study id: {dicom_data.StudyID}")

    if hasattr(dicom_data, "SOPClassUID"):
        return (dicom_data.StudyInstanceUID, dicom_data.SeriesInstanceUID)
    else:
        return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Print the patient name of a DICOM file"
    )
    parser.add_argument("dicom_file")
    read_dicom_name(parser.parse_args().dicom_file)
