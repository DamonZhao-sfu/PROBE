from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from probe.representations.features import (
    build_pair_message,
    build_row_message,
    exclude_reflexive_pairs,
    extract_columns,
    extract_image_columns,
    row_contents,
)

MMQA_Q2A_GT = {
    ("0", "117d500aaa630023c4038b8268b309c0.png"),
    ("5", "117d500aaa630023c4038b8268b309c0.png"),
    ("6", "117d500aaa630023c4038b8268b309c0.png"),
    ("9", "117d500aaa630023c4038b8268b309c0.png"),
    ("10", "117d500aaa630023c4038b8268b309c0.png"),
}

MMQA_Q7_GT = {
    ("British Airways", "cwncgabxti09zmf36t4phvaz1xzv10wu.png"),
    ("Delta Air Lines", "1sz0kf8wcmj0q8n3pu6mg61gl158vvz1.png"),
    ("Discover Airlines", "nqr1pjql5qs3dp8rz2a4zzq7rn0xyp6k.png"),
    ("Edelweiss Air", "6zpijbg5jv4jftpftpmla6xbizne28d9.png"),
    ("Virgin Atlantic", "antbx4oxst0z5o6pe2g1thrjr0dz073j.png"),
}

LRO_113_GT = {
    ("Mark Sedwill ", "Mark Bryson-Richardson"),
    ("Richard Clarke", "Richard Montgomery"),
}

LRO_121_GT = {
    ("Nhs Supply Chain", "NHS SUPPLY CHAIN"),
    ("Novartis Pharmaceuticals Uk Ltd", "NOVARTIS PHARMACEUTICALS UK LTD"),
    ("Roche Diagnostics Limited", "ROCHE PRODUCTS LTD"),
    ("Csc", "CSC COMPUTER SCIENCES LTD"),
    ("Philips Healthcare", "PHILIPS HEALTHCARE"),
    ("Nhs Blood And Transplant", "NHS BLOOD & TRANSPLANT"),
    ("NHS Litigation Authority", "NHS LITIGATION AUTHORITY"),
}

LRO_202_GT = {("a-456", "b-434"), ("a-569", "b-534"), ("a-701", "b-653")}

LRO_305_GT = {
    ("CDSCode", "CDSCode"),
    ("County Code", "County"),
    ("District Code", "NCESDist"),
    ("District Name", "District"),
    ("School Name", "School"),
    ("District Type ", "DOCType"),
    ("School Type", "SOCType"),
    ("Educational Option Type", "EdOpsName"),
    ("Charter School (Y/N)", "Charter"),
    ("Charter School Number", "CharterNum"),
    ("Charter Funding Type", "FundingType"),
}

ECOMM_Q6_CATEGORIES = [
    (
        "Dress",
        "A dress is a one-piece outer garment that is worn on the torso, hangs down over the legs, and often consists of a bodice attached to a skirt.",
    ),
    (
        "Bottomwear",
        "Bottomwear refers to clothing worn on the lower part of the body, such as trousers, jeans, skirts, shorts, and leggings.",
    ),
    (
        "Socks",
        "Socks are a type of clothing worn on the feet, typically made of soft fabric, designed to provide comfort and warmth.",
    ),
    (
        "Topwear",
        "Topwear refers to clothing worn on the upper part of the body, such as shirts, blouses, t-shirts, and jackets.",
    ),
    (
        "Innerwear",
        "Innerwear refers to clothing worn beneath outer garments, typically close to the skin, such as underwear, bras, and undershirts.",
    ),
]


@dataclass
class LoadedWorkload:
    name: str
    operator: str
    modality: str
    prompt: str
    left_contents: list[dict] | None
    right_contents: list[dict]
    messages: list[Any]
    keys: list[Any]
    ground_truth_keys: set[Any]
    ground_truth_mask: np.ndarray


def _norm_id(val: Any) -> str:
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def _build_filter_workload(
    name: str,
    modality: str,
    prompt: str,
    df: pd.DataFrame,
    keys: list[Any],
    gt_keys: set[Any],
) -> LoadedWorkload:
    columns = extract_columns(prompt) or df.columns.tolist()
    img_cols = extract_image_columns(prompt)
    records = df.to_dict("records")
    messages = [build_row_message(r, prompt, columns, img_cols) for r in records]
    right_c = row_contents(records, columns, img_cols)
    gt_mask = np.array([k in gt_keys for k in keys], dtype=bool)
    return LoadedWorkload(
        name=name,
        operator="filter",
        modality=modality,
        prompt=prompt,
        left_contents=None,
        right_contents=right_c,
        messages=messages,
        keys=keys,
        ground_truth_keys=gt_keys,
        ground_truth_mask=gt_mask,
    )


def _build_join_workload(
    name: str,
    modality: str,
    prompt: str,
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    key_fn,
    gt_keys: set[Any],
    *,
    exclude_self_cols: tuple[str, str] | None = None,
) -> LoadedWorkload:
    all_cols = extract_columns(prompt)
    left_cols = [c for c in all_cols if c in left_df.columns] or left_df.columns.tolist()
    right_cols = [c for c in all_cols if c in right_df.columns] or right_df.columns.tolist()
    img_cols = extract_image_columns(prompt)
    left_recs = left_df.to_dict("records")
    right_recs = right_df.to_dict("records")
    pairs = [(i, j) for i in range(len(left_recs)) for j in range(len(right_recs))]
    if exclude_self_cols is not None:
        pairs = exclude_reflexive_pairs(pairs, left_recs, right_recs, exclude_self_cols)

    left_c_all = row_contents(left_recs, left_cols, img_cols)
    right_c_all = row_contents(right_recs, right_cols, img_cols)
    left_c = [left_c_all[i] for i, _ in pairs]
    right_c = [right_c_all[j] for _, j in pairs]
    messages = [
        build_pair_message(
            left_recs[i], right_recs[j], prompt, left_cols, right_cols, img_cols
        )
        for i, j in pairs
    ]
    keys = [key_fn(left_recs[i], right_recs[j]) for i, j in pairs]
    gt_mask = np.array([k in gt_keys for k in keys], dtype=bool)
    return LoadedWorkload(
        name=name,
        operator="join",
        modality=modality,
        prompt=prompt,
        left_contents=left_c,
        right_contents=right_c,
        messages=messages,
        keys=keys,
        ground_truth_keys=gt_keys,
        ground_truth_mask=gt_mask,
    )


def _column_descriptors(csv_path: Path, side: str, sample_n: int = 5) -> pd.DataFrame:
    pdf = pd.read_csv(csv_path, nrows=500)
    rows = []
    for col_name in pdf.columns:
        vals = pdf[col_name].dropna().astype(str).head(sample_n).tolist()
        rows.append({f"{side}_colname": col_name, f"{side}_samples": " | ".join(vals)})
    return pd.DataFrame(rows)


def _extract_ecomm_desc(styles: pd.DataFrame) -> pd.DataFrame:
    def _get_desc(val: Any) -> str:
        if isinstance(val, dict):
            desc = val.get("description")
            if isinstance(desc, dict):
                return str(desc.get("value") or "")
        return ""

    out = styles.copy()
    if "productDescriptors" in out.columns:
        out["description_text"] = out["productDescriptors"].apply(_get_desc)
    return out


def load_workload(
    query: str, data_dir: Path, lro_dir: Path | None = None
) -> LoadedWorkload:
    sb = data_dir / "SemBench" / "files"
    lro = lro_dir or (data_dir / "databases")

    if query == "mmqa_q2a":
        d = sb / "mmqa/data/sf_800"
        left = pd.read_csv(d / "ap_warrior.csv")
        right = pd.read_csv(d / "thalamusdb_images.csv")
        right["image_filepath"] = str(d / "images") + "/" + right["image_filename"].astype(str)
        prompt = (
            "You will be provided with a horse racetrack name and an image.\n"
            "Determine if the image shows the logo of the racetrack and A.P. Warrior was a contender.\n"
            "Racetrack: {text:Track}\n"
            "Image: {image:image_filepath}"
        )
        return _build_join_workload(
            query,
            "text+image",
            prompt,
            left,
            right,
            lambda a, b: (_norm_id(a["ID"]), str(b["image_filename"]).strip()),
            MMQA_Q2A_GT,
        )

    if query == "mmqa_q7":
        d = sb / "mmqa/data/sf_200"
        left = pd.read_csv(d / "tampa_international_airport.csv").drop_duplicates(["Airlines"])
        right = pd.read_csv(d / "thalamusdb_images.csv")
        right["image_filepath"] = str(d / "images") + "/" + right["image_filename"].astype(str)
        prompt = (
            "You will be provided with an airline name {text:Airlines} and its destination "
            "{text:Destinations} and an image {image:image_filepath}.\n"
            "Determine for each airline if the airline's destination is in Europe and if the "
            "image shows the logo of the airline."
        )
        return _build_join_workload(
            query,
            "text+image",
            prompt,
            left,
            right,
            lambda a, b: (str(a["Airlines"]).strip(), str(b["image_filename"]).strip()),
            MMQA_Q7_GT,
        )

    if query == "ecomm_q7":
        d = sb / "ecomm/data/sf_250"
        styles = _extract_ecomm_desc(pd.read_parquet(d / "styles_details.parquet"))
        styles = styles[styles["price"] <= 500].reset_index(drop=True)
        left = styles[["id", "productDisplayName", "description_text"]].rename(
            columns={
                "id": "left_id",
                "productDisplayName": "left_productDisplayName",
                "description_text": "left_description_text",
            }
        )
        right = styles[["id", "productDisplayName", "description_text"]].rename(
            columns={
                "id": "right_id",
                "productDisplayName": "right_productDisplayName",
                "description_text": "right_description_text",
            }
        )
        prompt = (
            "You will be given two product descriptions. Do both product descriptions describe\n"
            "products of the same category from the same brand, e.g., both are t-shirts from Adidas?\n\n"
            "The first product description is:\n"
            "{left_productDisplayName} - {left_description_text}\n\n"
            "The second product description is:\n"
            "{right_productDisplayName} - {right_description_text}"
        )
        gt = set(pd.read_csv(sb / "ecomm/raw_results/ground_truth/Q7.csv").iloc[:, 0].astype(str).str.strip())
        return _build_join_workload(
            query,
            "text",
            prompt,
            left,
            right,
            lambda a, b: f"{_norm_id(a['left_id'])}-{_norm_id(b['right_id'])}",
            gt,
        )

    if query == "ecomm_q8":
        d = sb / "ecomm/data/sf_250"
        styles = _extract_ecomm_desc(pd.read_parquet(d / "styles_details.parquet"))
        styles = styles[styles["description_text"].str.len() >= 3000].reset_index(drop=True)
        img_map = pd.read_parquet(d / "image_mapping.parquet")
        left = styles[["id", "productDisplayName", "description_text"]].rename(
            columns={
                "id": "style_id",
                "productDisplayName": "left_productDisplayName",
                "description_text": "left_description_text",
            }
        )
        right = pd.DataFrame(
            {
                "image_id": img_map["id"],
                "right_image_filepath": str(d / "images") + "/" + img_map["filename"].astype(str),
            }
        )
        prompt = (
            "Does the image fit the product description?\n"
            "Image: {image:right_image_filepath}\n"
            "Product name: {left_productDisplayName}\n"
            "Product description: {left_description_text}"
        )
        gt = set(pd.read_csv(sb / "ecomm/raw_results/ground_truth/Q8.csv").iloc[:, 0].astype(str).str.strip())
        return _build_join_workload(
            query,
            "text+image",
            prompt,
            left,
            right,
            lambda a, b: f"{_norm_id(a['style_id'])}-{_norm_id(b['image_id'])}",
            gt,
        )

    if query == "ecomm_q9":
        d = sb / "ecomm/data/sf_250"
        styles = pd.read_parquet(d / "styles_details.parquet")
        img_map = pd.read_parquet(d / "image_mapping.parquet")
        valid_colors = {"Black", "Blue", "Red", "White", "Orange", "Green"}
        styles = styles[
            styles["baseColour"].isin(valid_colors)
            & (styles["colour1"] == "")
            & (styles["colour2"] == "")
            & (styles["price"] < 800)
        ]
        style_ids = set(styles["id"].astype(str))
        img_map = img_map[img_map["id"].astype(str).isin(style_ids)].copy()
        img_map["image_filepath"] = str(d / "images") + "/" + img_map["filename"].astype(str)
        left = img_map[["id", "image_filepath"]].rename(
            columns={"id": "left_id", "image_filepath": "left_image_filepath"}
        )
        right = img_map[["id", "image_filepath"]].rename(
            columns={"id": "right_id", "image_filepath": "right_image_filepath"}
        )
        prompt = (
            "Determine whether both images display objects of the same category\n"
            "(e.g., both are shoes, both are bags, etc.) and whether these objects\n"
            "share the same dominant surface color. Disregard any logos, text, or\n"
            "printed graphics on the objects. There might be other objects in the\n"
            "images. Only focus on the main object. Base your comparison solely on\n"
            "object type and overall surface color.\n"
            "Left image: {image:left_image_filepath}\n"
            "Right image: {image:right_image_filepath}"
        )
        gt = set(pd.read_csv(sb / "ecomm/raw_results/ground_truth/Q9.csv").iloc[:, 0].astype(str).str.strip())
        return _build_join_workload(
            query,
            "text+image",
            prompt,
            left,
            right,
            lambda a, b: f"{_norm_id(a['left_id'])}-{_norm_id(b['right_id'])}",
            gt,
            exclude_self_cols=("left_id", "right_id"),
        )

    if query == "ecomm_q13":
        d = sb / "ecomm/data/sf_250"
        styles = _extract_ecomm_desc(pd.read_parquet(d / "styles_details.parquet"))
        img_map = pd.read_parquet(d / "image_mapping.parquet")
        styles["id_str"] = styles["id"].astype(str)
        img_map["id_str"] = img_map["id"].astype(str)
        merged = styles.merge(img_map[["id_str", "filename"]], on="id_str", how="inner")
        merged["image_filepath"] = str(d / "images") + "/" + merged["filename"].astype(str)
        prompt = (
            "You will receive a description of what a customer is looking for together with an image and a textual description of the product.\n"
            "Determine if they both match.\n\n"
            "I am looking for a running shirt for men with a round neck and short sleeves,\n"
            "preferably in blue or black, but not bright colors like white.\n"
            "Also definitely not green.\n"
            "It should be suitable for outdoor running in warm weather.\n"
            "If the t-shirt is not green, it should at least feature a striped design.\n\n"
            "The product has the following image {image:image_filepath} and textual description {productDisplayName} {description_text}"
        )
        gt = set(pd.read_csv(sb / "ecomm/raw_results/ground_truth/Q13.csv").iloc[:, 0].astype(str).str.strip())
        return _build_filter_workload(
            query, "text+image", prompt, merged, [_norm_id(v) for v in merged["id"]], gt
        )

    if query == "cars_q3":
        d = sb / "cars/data/sf_157376"
        cars = pd.read_csv(d / "car_data_157376.csv")
        imgs = pd.read_csv(d / "image_car_data_157376.csv")
        imgs["image_path"] = str(data_dir / "SemBench") + "/" + imgs["image_path"].astype(str)
        merged = cars[cars["transmission"] == "Manual"].merge(imgs, on="car_id", how="inner")
        prompt = (
            "You are given an image of a vehicle or its parts. "
            "Return true if the car is NOT damaged (pristine / no visible damage). "
            "Image: {image:image_path}"
        )
        gt = set(pd.read_csv(sb / "cars/raw_results/ground_truth/gt_1536/Q3_157376.csv").iloc[:, 0].astype(str).str.strip())
        return _build_filter_workload(
            query, "text+image", prompt, merged, [str(v).strip() for v in merged["vin"]], gt
        )

    if query == "cars_q4":
        d = sb / "cars/data/sf_157376"
        complaints = pd.read_csv(d / "text_complaints_data_157376.csv")
        prompt = (
            "You are given a textual complaint about a vehicle. Return true if "
            "the complaint describes a problem with the car's engine (or a "
            "component directly connected to the engine), false otherwise.\n"
            "Complaint: {summary}"
        )
        gt_df = pd.read_csv(
            sb / "cars/raw_results/ground_truth/gt_1536/Q4_ground_truth_rows_sf157376.csv",
            dtype=str,
        )
        col_name = "car_id" if "car_id" in gt_df.columns else gt_df.columns[0]
        gt = {_norm_id(v) for v in gt_df[col_name].dropna()}
        return _build_filter_workload(
            query, "text", prompt, complaints, [_norm_id(v) for v in complaints["car_id"]], gt
        )

    if query == "cars_q8":
        d = sb / "cars/data/sf_157376"
        cars = pd.read_csv(d / "car_data_157376.csv")
        imgs = pd.read_csv(d / "image_car_data_157376.csv")
        imgs["image_path"] = str(data_dir / "SemBench") + "/" + imgs["image_path"].astype(str)
        merged = cars.merge(imgs, on="car_id", how="inner")
        prompt = (
            "You are given an image of a vehicle or its parts. "
            "Return true if car has both, puncture and paint scratches. "
            "Image: {image:image_path}"
        )
        gt = set(pd.read_csv(sb / "cars/raw_results/ground_truth/gt_1536/Q8_157376.csv").iloc[:, 0].astype(str).str.strip())
        return _build_filter_workload(
            query, "text+image", prompt, merged, [_norm_id(v) for v in merged["car_id"]], gt
        )

    if query == "animals_q1":
        frame = pd.read_csv(sb / "animals/data/sf_1600/image_data.csv")
        gt = {
            str(i)
            for i, sp in enumerate(frame["Species"].astype(str))
            if "ZEBRA" in sp
        }
        prompt = "Does the image contain a zebra? Image: {image:ImagePath}"
        return _build_filter_workload(
            query,
            "text+image",
            prompt,
            frame.drop(columns=["Species"]),
            [str(i) for i in range(len(frame))],
            gt,
        )

    if query == "lro_113":
        home = pd.read_csv(lro / "santos/home_office_senior_officials_travel_data_return.csv")
        travel = pd.read_csv(lro / "santos/travel-exp-April-June-2018.csv")
        left = home[["Name of Official"]].dropna().drop_duplicates().rename(
            columns={"Name of Official": "left_name"}
        )
        right = travel[["Senior Officials Name"]].dropna().drop_duplicates().rename(
            columns={"Senior Officials Name": "right_name"}
        )
        prompt = (
            "Determine whether the two senior government official names share the same first name "
            "(first given name, ignoring middle names / hyphenated parts).\n\n"
            "Official A: {left_name}\nOfficial B: {right_name}"
        )
        return _build_join_workload(
            query,
            "text",
            prompt,
            left,
            right,
            lambda a, b: (str(a["left_name"]), str(b["right_name"])),
            LRO_113_GT,
        )

    if query == "lro_121":
        april = pd.read_csv(lro / "santos/01.Apr_2018.csv")
        may = pd.read_csv(lro / "santos/2015_05_expenditure.csv")
        left = april[["Supplier"]].dropna().drop_duplicates().rename(
            columns={"Supplier": "left_Supplier"}
        )
        right = may[["Supplier"]].dropna().drop_duplicates().rename(
            columns={"Supplier": "right_Supplier"}
        )
        prompt = (
            "Determine whether these two supplier names refer to the same organisation "
            "(ignoring case, abbreviations, punctuation, trailing legal suffixes such as "
            "Ltd/Limited, and minor formatting differences).\n\n"
            "Supplier A: {left_Supplier}\nSupplier B: {right_Supplier}"
        )
        return _build_join_workload(
            query,
            "text",
            prompt,
            left,
            right,
            lambda a, b: (str(a["left_Supplier"]), str(b["right_Supplier"])),
            LRO_121_GT,
        )

    if query == "lro_202":
        imdb = pd.read_csv(lro / "movies/imdb.csv")
        tomato = pd.read_csv(lro / "movies/rotten_tomatoes.csv")
        imdb = imdb[pd.to_numeric(imdb["Rating"], errors="coerce") > 8.3]
        tomato = tomato[pd.to_numeric(tomato["Rating"], errors="coerce") > 8.5]
        left = imdb[["ID", "Title", "Year", "Director", "Genre"]].rename(
            columns={c: f"left_{c}" for c in ("ID", "Title", "Year", "Director", "Genre")}
        )
        right = tomato[["ID", "Title", "Year", "Director", "Genre"]].rename(
            columns={c: f"right_{c}" for c in ("ID", "Title", "Year", "Director", "Genre")}
        )
        prompt = (
            "Determine whether the two records refer to the same movie (same film, identified by "
            "matching title + year + director even if formatting differs).\n\n"
            "IMDb: title={left_Title} | year={left_Year} | director={left_Director} | genre={left_Genre}\n"
            "Rotten Tomatoes: title={right_Title} | year={right_Year} | director={right_Director} | genre={right_Genre}"
        )
        return _build_join_workload(
            query,
            "text",
            prompt,
            left,
            right,
            lambda a, b: (str(a["left_ID"]), str(b["right_ID"])),
            LRO_202_GT,
        )

    if query == "lro_305":
        left = _column_descriptors(lro / "california_schools/frpm.csv", "left")
        right = _column_descriptors(lro / "california_schools/schools.csv", "right")
        prompt = (
            "Determine whether the two columns from different tables describe the same real-world "
            "feature (same semantic attribute), using the column names and sample values.\n\n"
            "Table A column: name={left_colname} | samples={left_samples}\n"
            "Table B column: name={right_colname} | samples={right_samples}"
        )
        return _build_join_workload(
            query,
            "text",
            prompt,
            left,
            right,
            lambda a, b: (str(a["left_colname"]), str(b["right_colname"])),
            LRO_305_GT,
        )

    if query == "cars_q7":
        d = sb / "cars/data"
        imgs = pd.read_csv(d / "sf_157376/image_car_data_157376.csv")
        ann = pd.read_csv(d / "full_data/image_data_full.csv", dtype=str)
        merged = imgs[["image_id", "car_id"]].astype(str).merge(
            ann[["image_id", "car_id", "damage_status"]],
            on=["image_id", "car_id"],
            how="left",
        )
        gt = {
            _norm_id(cid)
            for cid in merged.loc[
                merged["damage_status"].fillna("").str.contains("dented", regex=False),
                "car_id",
            ]
        }
        imgs["image_path"] = str(data_dir / "SemBench") + "/" + imgs["image_path"].astype(str)
        prompt = (
            "You are given an image of a vehicle or its parts. "
            "Return true if the car is dented. Image: {image:image_path}"
        )
        return _build_filter_workload(
            query, "text+image", prompt, imgs, [_norm_id(v) for v in imgs["car_id"]], gt
        )

    if query == "ecomm_q6":
        d = sb / "ecomm/data/sf_4000"
        styles = pd.read_parquet(d / "styles_details.parquet")
        img_map = pd.read_parquet(d / "image_mapping.parquet")
        master = styles["masterCategory"].apply(
            lambda v: v.get("typeName") if isinstance(v, dict) else ""
        )
        sub = styles["subCategory"].apply(
            lambda v: v.get("typeName") if isinstance(v, dict) else ""
        )
        excluded = {"Saree", "Apparel Set", "Loungewear and Nightwear"}
        keep_ids = set(styles[(master == "Apparel") & (~sub.isin(excluded))]["id"].astype(str))
        img_map = img_map[img_map["id"].astype(str).isin(keep_ids)].copy()
        left = pd.DataFrame(
            {
                "left_id": img_map["id"].astype(str),
                "left_image_filepath": str(d / "images") + "/" + img_map["filename"].astype(str),
            }
        )
        right = pd.DataFrame(
            ECOMM_Q6_CATEGORIES, columns=["right_category", "right_description"]
        )
        prompt = (
            'Does this product image show a "{right_category}"?\n'
            "Category definition: {right_description}\n"
            "Answer True if the image depicts this category, False otherwise.\n\n"
            "Image: {image:left_image_filepath}"
        )
        gt_df = pd.read_csv(sb / "ecomm/raw_results/ground_truth_sf4000/Q6.csv", dtype=str)
        gt = {
            (_norm_id(r.iloc[0]), str(r.iloc[1]).strip().lower())
            for _, r in gt_df.iterrows()
        }
        return _build_join_workload(
            query,
            "text+image",
            prompt,
            left,
            right,
            lambda a, b: (_norm_id(a["left_id"]), str(b["right_category"]).strip().lower()),
            gt,
        )

    if query == "movie_q5":
        reviews = pd.read_csv(sb / "movie/data/sf_1000/Reviews.csv")
        reviews = reviews[
            (reviews["id"] == "ant_man_and_the_wasp_quantumania")
            & reviews["reviewText"].notna()
        ].reset_index(drop=True)
        left = reviews[["id", "reviewId", "reviewText"]].rename(
            columns={"id": "left_id", "reviewId": "left_reviewId", "reviewText": "left_reviewText"}
        )
        right = reviews[["id", "reviewId", "reviewText"]].rename(
            columns={"id": "right_id", "reviewId": "right_reviewId", "reviewText": "right_reviewText"}
        )
        prompt = (
            "These two movie reviews express the same sentiment - either both are positive or both are negative.\n"
            'Review 1: "{left_reviewText}"\n'
            'Review 2: "{right_reviewText}"'
        )
        gt_df = pd.read_csv(sb / "movie/raw_results/ground_truth/Q5.csv", dtype=str)
        gt = {
            (str(r.iloc[0]), tuple(sorted([str(r.iloc[1]), str(r.iloc[2])])))
            for _, r in gt_df.iterrows()
        }
        return _build_join_workload(
            query,
            "text",
            prompt,
            left,
            right,
            lambda a, b: (
                str(a["left_id"]),
                tuple(sorted([str(a["left_reviewId"]), str(b["right_reviewId"])])),
            ),
            gt,
            exclude_self_cols=("left_reviewId", "right_reviewId"),
        )

    raise ValueError(f"unknown workload: {query}")
