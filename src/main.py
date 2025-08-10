from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import tempfile
import os
from similarity_search import SimilaritySearch
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Set CORS to allow requests from the Next.js frontend (http://localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],  # Allows all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers (e.g., Authorization)
)

similarity_search = SimilaritySearch()

@app.post("/api/upload-obj")
async def upload_obj(label_left:int, label_damaged:int, label_right:int, label_opposite:int, file_left: UploadFile = File(...), file_right:UploadFile = File(...), file_opposite:UploadFile = File(...)):
    if file_left.content_type != "application/octet-stream" and not file_left.filename.endswith(".obj"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an OBJ file.")
    if file_right.content_type != "application/octet-stream" and not file_right.filename.endswith(".obj"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an OBJ file.")
    if file_opposite.content_type != "application/octet-stream" and not file_opposite.filename.endswith(".obj"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an OBJ file.")

    # Read the content of the file (you can save it, process it, etc.)
    content_left = await file_left.read()
    content_right = await file_right.read()
    content_opposite = await file_opposite.read()

    # Create a temporary directory
    temp_dir = tempfile.mkdtemp()

    
    # Define the full path for the temporary file


    # FID MUST MATCH TO THE TEETH WE UPLOAD
    # left_path = os.path.join(temp_dir, "0DNK2I7H_lower_fid22.obj")
    # right_path = os.path.join(temp_dir, "0DNK2I7H_lower_fid23.obj")
    # opposite_path = os.path.join(temp_dir, "0DNK2I7H_lower_fid24.obj")

    left_path = os.path.join(temp_dir, "Left.obj")
    right_path = os.path.join(temp_dir, "Right.obj")
    opposite_path = os.path.join(temp_dir, "Opposite.obj")

    with open(left_path, 'wb') as f:
        f.write(content_left)

    with open(right_path, 'wb') as f:
        f.write(content_right)

    with open(opposite_path, 'wb') as f:
        f.write(content_opposite)

    pid, all_results_pid, dice_scores = similarity_search.get_similarity_multiple_teeth([left_path, right_path, opposite_path], [label_left, label_right, label_opposite], label_damaged)

    print(pid)
    
    # print(output_file)
    if label_damaged < 30:
        category = 'upper'
    else:
        category = 'lower'



    # pid = 'ZKJEPFDD' # MANUALLY SETTING PID TODO JUST TO MAKE SURE ONLY SIMILARITY CODE IS RANDOM AND OTHER ALL CODE ARE DETERMINISTIC


    output_file = f"/home/shirshak/Teeth3DS_individual_teeth/individual_teeth/{pid}_{category}_fid{label_damaged}.obj"

    print(output_file)

    final_crown_templates = similarity_search.get_similar_crowns(output_file, label_damaged=label_damaged)

    json_holder = {}
    json_holder["Most Similar Jaw Filename :"] = output_file

    for i in range(len(final_crown_templates)): 
        file_i = list(final_crown_templates.items())[i]
        json_holder[f"{i} Similar"] = file_i

    return JSONResponse(json_holder)
    # return FileResponse(output_file, media_type="application/octet-stream",  filename=f"{pid}_{category}_fid{label_damaged}.obj")

@app.get("/api/get-thumbnail")
async def get_thumbnail(pid: str = Query(..., description="The PID of the patient"), fid: str = Query(..., description="The FID of the image")):
    # Construct the file path based on PID and FID
    image_path = f"data_original/02_thumbnail_lower/{pid}/{pid}_lower_{fid}.png"
    
    # Check if the file exists
    if not os.path.isfile(image_path):
        raise HTTPException(status_code=404, detail="Image not found")
    
    return FileResponse(image_path, media_type="image/png")

@app.get("/api/get-obj")
async def get_obj(pid: str = Query(..., description="The PID of the patient"), fid: str = Query(..., description="The FID of the image")):
    # Construct the file path based on PID and FID
    if int(fid.split("fid")[-1]) < 30:
        category = 'upper'
    else:
        category = 'lower'
    obj_path = f"/home/shirshak/teeth-similarity-api/individual_teeth/{pid}_{category}_{fid}.obj"
    # print(obj_path)
    # Check if the file exists
    if not os.path.isfile(obj_path):
        raise HTTPException(status_code=404, detail="Image not found")
    
    return FileResponse(obj_path, media_type="application/octet-stream",  filename=f"{pid}_{category}_{fid}.obj")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
