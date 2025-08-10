from dgcnn import DGCNN
import torch
from utils import load_point_cloud, load_data_from_json, load_voxel_grid, compute_voxel_dice_score
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import torch.nn as nn
from collections import defaultdict
from tqdm import tqdm 
import os 

class SimilaritySearch:
    def __init__(self):
        torch.manual_seed(0)
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.load_model_and_checkpoint()
        self.model.eval()

    def load_model_and_checkpoint(self):
        self.model = DGCNN(device=self.device, output_channels=32)
        self.model = self.model.to(self.device)

        self.checkpoint = torch.load("best_model.pth")
        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        
        # self.model.dp1 = nn.Identity()
        # self.model.dp2 = nn.Identity()
        self.model.linear3 = nn.Identity()

    def find_top_n_similar_feature_vectors(self, query_vector, data, top_n=-1):
        all_feature_vectors = np.array([entry['feature_vector'] for entry in data])
        similarities = cosine_similarity(query_vector, all_feature_vectors).flatten()
        if top_n != -1:
            top_n_indices = np.argsort(-similarities)[:top_n]
        else:
            top_n_indices = np.argsort(-similarities)[:]
        
        similarities = [similarities[index] for index in top_n_indices]
        return top_n_indices, similarities
    
    def get_pid_fid_from_indices(self, indices, data):
        pids = []
        fids = []
        for idx in indices:
            thumbnail_path = data[idx]['thumbnail_location']
            pids.append(thumbnail_path.split('/')[-1].split('_')[0])
            fids.append(thumbnail_path.split('/')[-1].split('.')[0].split('_')[-1])
        return pids, fids
    
    def pack_json(self, pids, fids, similarity_score, dice_score):
        ranked_data = [
            {
                'pid': pid,
                'fid': fid,
                'similarity_score': score,
                'dice_score': dice
            }
            for pid, fid, score, dice in zip(pids, fids, similarity_score, dice_score)
        ]

        # Return the list of dictionaries, FastAPI will handle JSON serialization
        return ranked_data
    
    def get_similarity(self, obj_path):
        data_point_cloud_orig = load_point_cloud(obj_path)
        data_point_cloud = data_point_cloud_orig.to(self.device).unsqueeze(0).permute(0,2,1)

        # orig_mesh = load_voxel_grid(obj_path)

        with torch.no_grad():
            original_feature_256 = self.model(data_point_cloud)

        original_feature_256 = original_feature_256.cpu().numpy()

        feature_data = load_data_from_json('feature_info.json')

        top_10_indices, simil = self.find_top_n_similar_feature_vectors(original_feature_256, feature_data, top_n=-1)

        pids, fids = self.get_pid_fid_from_indices(top_10_indices, feature_data)

        # dices = []

        # for pid, fid in zip(pids, fids):

        #     if int(fid.split("fid")[-1]) < 30:
        #         category = 'upper'
        #     else:
        #         category = 'lower'

        #     sim_obj_path = f"./individual_teeth/{pid}_{category}_{fid}.obj"
        #     similar_mesh = load_voxel_grid(sim_obj_path)
        #     dices.append(compute_voxel_dice_score(orig_mesh, similar_mesh))

        # print(dices)
        # return self.pack_json(pids, fids, simil, dices)
        return pids, fids, simil#, dices

    # There might be some missing tooth as well, so we need to take that into account
    def filter_ids_with_min_teeth(self, all_results, min_teeth=3):
        filtered_results = {}
        for id_code, teeth_data in all_results.items():
            num_teeth = len(teeth_data) if hasattr(teeth_data, '__len__') else 0
            # Only keep IDs with at least min_teeth
            if num_teeth >= min_teeth:
                filtered_results[id_code] = teeth_data
        return filtered_results

    def get_dice(self, all_results, teeth_paths, pid):
        dice_scores = []
        dice_scores_dict = {}

        for row, teeth_path in zip(all_results[pid], teeth_paths):
            if int(row[0].split("fid")[-1]) < 30:
                category = 'upper'
            if int(row[0].split("fid")[-1]) > 30:
                category = 'lower'

            sim_obj_path = f"/home/shirshak/Teeth3DS_individual_teeth/individual_teeth/{pid}_{category}_{row[0]}.obj"

            orig_mesh = load_voxel_grid(teeth_path)
            similar_mesh = load_voxel_grid(sim_obj_path)

            dice_score = compute_voxel_dice_score(orig_mesh, similar_mesh)

            dice_scores.append(dice_score)

            dice_scores_dict[sim_obj_path] = dice_score

        return dice_scores_dict, dice_scores, float(np.array(dice_scores).mean())

    def get_tooth_path(self, indiv_tooth_fid_with_similarity, pid):
        if int(indiv_tooth_fid_with_similarity[0].split("fid")[-1]) < 30:
            category = 'upper'
        else:
            category = 'lower'
        tooth_path = f"/home/shirshak/Teeth3DS_individual_teeth/individual_teeth/{pid}_{category}_{indiv_tooth_fid_with_similarity[0]}.obj"
        return tooth_path
    

    def get_similarity_multiple_teeth(self, teeth_paths, tooth_labels, label_damaged):
        if len(teeth_paths) != len(tooth_labels):
            raise ValueError("Number of tooth paths must match number of tooth labels")
        
        # Similarity for each tooth
        all_results = {}
        for tooth_path, tooth_label in tqdm(zip(teeth_paths, tooth_labels)):
            # target_tooth_number = int(tooth_path.split("/")[-1].split(".")[0].split("fid")[1])
            pids, fids, similarity_scores = self.get_similarity(tooth_path)

            for pid, fid, similarity_score in zip(pids, fids, similarity_scores):
                # print(pid)
                # print(fid)
                fid_number = int(fid.split("fid")[-1])

                if fid_number == tooth_label: # because fid ====> fid32, so to only extract 32
                    if pid in all_results:
                        all_results[pid].append([fid, similarity_score])
                    else:
                        all_results[pid] = [[fid, similarity_score]]
        
        # print(all_results)

        avg_similarity_score = {}
        for result_key in all_results.keys():
            avg_similarity_score[result_key] = sum(item[1] for item in all_results[result_key]) / len(all_results[result_key])

        # Sort the avg_similarity score
        avg_similarity_score = sorted(avg_similarity_score.items(), key=lambda item: item[1], reverse=True)

        # print(avg_similarity_score[:5])

        avg_dice_score = {}
        top_10_similar_embeddings = 10
        for i in range(top_10_similar_embeddings):
            pid = avg_similarity_score[i][0]
            # print(self.get_dice(all_results, teeth_paths, pid))
            _, _, total_dice = self.get_dice(all_results, teeth_paths, pid)
            avg_dice_score[pid] = total_dice

        # Sort the avg dice score
        avg_dice_score = sorted(avg_dice_score.items(), key=lambda item: item[1], reverse=True)

        # # find_top_n_similarity = 10
        # # for i in range(find_top_n_similarity):
        # #     pid = avg_dice_score[i][0]
        # #     # print(self.get_dice(all_results, teeth_paths, pid))
        # #     # print(all_results[pid])
        # #     [left_dice, right_dice, opposite_dice], _ = self.get_dice(all_results, teeth_paths, pid)

        # #     left_simil, right_simil, opposite_simil = all_results[pid][0][1], all_results[pid][1][1], all_results[pid][2][1]
            
        # #     left_tooth_path = self.get_tooth_path(all_results[pid][0], pid)
        # #     right_tooth_path = self.get_tooth_path(all_results[pid][1], pid)
        # #     opposite_tooth_path = self.get_tooth_path(all_results[pid][2], pid)

        # #     return self.pack_json(pid, [left_simil, right_simil, opposite_simil], [left_tooth_path, right_tooth_path, opposite_tooth_path], [left_dice, right_dice, opposite_dice])

        # Since 1st similar tooth gives itself, so we find 2nd most similar tooth, i.e at 1st position 
        # print(avg_dice_score)

        def get_existing_obj_path(avg_dice_score, category, label_damaged):
            for i in range(len(avg_dice_score)):
                pid = avg_dice_score[i][0]
                avgg_dice_score = avg_dice_score[i][1]

                path = f"/home/shirshak/00_teeth_similarity_matching/individual_teeth/{pid}_{category}_fid{label_damaged}.obj"
                
                if os.path.exists(path):
                    return pid, avgg_dice_score

            assert "All top 10 most similar jaw had the abutment tooth missing so couldn't return anything"
            return None, None

        if label_damaged < 30:
            category = 'upper'
        else:
            category = 'lower'

        pid, avgg_dice_score = get_existing_obj_path(avg_dice_score, category, label_damaged)

        # print(avgg_dice_score)
        # pid = avg_dice_score[1][0] # Gives PID For 2nd position, as most similar on 2nd position tooth
        # avg_dice_score = avg_dice_score[1][1] # Gives PID For 2nd position, as most similar on 1st position tooth


        # print("-----------------------------------")
        # print(self.get_dice(all_results, teeth_paths, pid))
        dice_scores_dict, dice_scores, _ = self.get_dice(all_results, teeth_paths, pid)

        return pid, all_results[pid], {"dice_scores_dict":dice_scores_dict, "avg_dice_score":avgg_dice_score}, 


    def get_similar_crowns(self, tooth_obj_path, label_damaged):
        data_point_cloud_orig = load_point_cloud(tooth_obj_path, num_points=2048)
        data_point_cloud = data_point_cloud_orig.transpose(0, 1).unsqueeze(0).to(self.device)
        
        # print(data_point_cloud.shape)

        orig_mesh = load_voxel_grid(tooth_obj_path)

        # print(data_point_cloud.shape)


        with torch.no_grad():
            original_feature_256 = self.model(data_point_cloud)

        original_feature_256 = original_feature_256.cpu().numpy()
        feature_data = load_data_from_json('feature_info_client_data.json')

        new_feature_data = self.get_feature_data_of_selected_label_only(feature_data, label_damaged)

        # print(new_feature_data)

        top_10_indices, simil = self.find_top_n_similar_feature_vectors(original_feature_256, new_feature_data, top_n=-1)

        # print(len(top_10_indices))
        # print(feature_data)
        final_scores = {}
        for index, similarity in zip(top_10_indices, simil):
            sim_obj_path = new_feature_data[index]['mesh_location']
            # print(sim_obj_path)

            similar_mesh = load_voxel_grid(sim_obj_path)
            dice_score = compute_voxel_dice_score(orig_mesh, similar_mesh)
            final_scores[sim_obj_path] =[f"Similarity Score : {similarity}", f"Dice Score : {dice_score}"]
        # Sort the final scores according to the dice_scores 
        sorted_final_scores = dict(sorted(final_scores.items(), key=lambda item: item[1][1], reverse=True))

        # print(sorted_final_scores)
        return sorted_final_scores


    def get_feature_data_of_selected_label_only(self, feature_data, label_damaged):
        data_json = []
        # print(len(feature_data))
        for i in range(len(feature_data)):
            # print(feature_data[i]['label'])
            if int(feature_data[i]['label']) == int(label_damaged):
                data_json.append({
                "mesh_location": feature_data[i]['mesh_location'],
                "label": feature_data[i]['label'], 
                "feature_vector": feature_data[i]['feature_vector']
                })
        # print(data_json)
        return data_json


