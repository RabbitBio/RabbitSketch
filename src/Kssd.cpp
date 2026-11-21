#include "api/OpenMPCompat.h"
#include "Sketch.h"
#include "KssdBuild.h"
#include "Kssd.h"
#include "estimators/SimilarityThreshold.h"
#include <mutex>
#include <tuple>
#include <cstdio>
#include <math.h>
#include <sys/stat.h>
#include <immintrin.h>
#include <cstring>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <stdint.h>
#include <queue>
#include <algorithm>
#include "phmap.h"
//#include "Kssd.h"
#include <shuffle.h>
#include <err.h>
#include <fstream>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include "common.h"
#include "rank/CanonicalKmer.h"
#include "rank/RankStream.h"
#define COMPONENT_SZ 7
//#define MIN_SUBCTX_DIM_SMP_SZ 4096
#define _64MASK 0xffffffffffffffffLLU
#define CTX_SPC_USE_L 8
#define LD_FCTR 0.6

using namespace std;

#define H1(K, HASH_SZ) ((K) % (HASH_SZ))
#define H2(K, HASH_SZ) (1 + (K) % ((HASH_SZ)-1))
#define HASH(K, I, HASH_SZ) ((H1(K, HASH_SZ) + I * H2(K, HASH_SZ)) % HASH_SZ)

#define PATHLEN 256

using Sketch::sketchInfo_t;
bool isSketchFile(string inputFile){
	auto startPos = inputFile.find_last_of('.');
	if(startPos == string::npos) return false;
	string suffixName = inputFile.substr(startPos+1);
	if(suffixName == "sketch")	return true;
	else return false;
}

namespace Sketch{
	void saveSketches(vector<Sketch::KssdLite>& sketches, Sketch::sketchInfo_t& info, string outputFile){
		bool use64 = info.half_k - info.drlevel > 8 ? true : false;
		FILE * fp = fopen(outputFile.c_str(), "w+");
		int sketchNumber = sketches.size();
		info.genomeNumber = sketchNumber;
		info.id = (info.half_k << 8) + (info.half_subk << 4) + info.drlevel;
		fwrite(&info, sizeof(Sketch::sketchInfo_t), 1, fp);

		int * genomeNameSize = new int[sketchNumber];
		int * hashsize = new int[sketchNumber];
		//uint64_t totalNumber = 0;
		//uint64_t totalLength = 0;
		for(int i = 0; i < sketchNumber; i++){
			genomeNameSize[i] = sketches[i].fileName.length();
			if(use64)
				hashsize[i] = sketches[i].hashList64.size();
			else
				hashsize[i] = sketches[i].hashList.size();
			//totalNumber += hashsize[i];
			//totalLength += genomeNameSize[i];
		}
		//cerr << "the sketches size is: " << sketchNumber << endl;
		//cerr << "the total hash number is: " << totalNumber << endl;
		//cerr << "the total name length is: " << totalLength << endl;
		//fwrite(&parameter, sizeof(kssd_parameter_t), 1, fp);
		//fwrite(&sketchNumber, sizeof(int), 1, fp);
		fwrite(genomeNameSize, sizeof(int), sketchNumber, fp);
		fwrite(hashsize, sizeof(int), sketchNumber, fp);
		for(int i = 0; i < sketchNumber; i++){
			const char * namePoint = sketches[i].fileName.c_str();
			fwrite(namePoint, sizeof(char), genomeNameSize[i], fp);
			if(use64){
				uint64_t * curPoint = sketches[i].hashList64.data();
				fwrite(curPoint, sizeof(uint64_t), hashsize[i], fp);
			}
			else{
				uint32_t * curPoint = sketches[i].hashList.data();
				fwrite(curPoint, sizeof(uint32_t), hashsize[i], fp);
			}
		}
		fclose(fp);
		delete [] genomeNameSize;
		delete [] hashsize;

	}




	void transSketches(vector<Sketch::KssdLite>& sketches, Sketch::sketchInfo_t& info, string dictFile, string indexFile, int numThreads){
		double t0 = get_sec();
		int half_k = info.half_k;
		int drlevel = info.drlevel;
		bool use64 = half_k - drlevel > 8 ? true : false;
		if(use64)
			cerr << "transSketches: use64" << endl;
		else
			cerr << "transSketches: not use64" << endl;

		if(use64){
			double t0 = get_sec();
			//size_t dict_size = (1LLU << (4*(half_k-drlevel))) / 64;
			//uint64_t* dict = (uint64_t*)malloc(dict_size * sizeof(uint64_t));
			//memset(dict, 0, dict_size * sizeof(uint64_t));
		phmap::flat_hash_map<uint64_t, vector<uint32_t>> hash_map_arr;
		for(size_t i = 0; i < sketches.size(); i++){
				#pragma omp parallel for num_threads(numThreads) schedule(dynamic)
				for(size_t j = 0; j < sketches[i].hashList64.size(); j++){
					uint64_t cur_hash = sketches[i].hashList64[j];
					//cerr << cur_hash << endl;
					//dict[cur_hash/64] |= (0x8000000000000000LLU >> (cur_hash % 64));
					hash_map_arr.insert({cur_hash, vector<uint32_t>()});
					hash_map_arr[cur_hash].push_back(i);
				}
			}
			//string filterFile = indexFile + ".filter";
			//FILE* fp_filter = fopen(filterFile.c_str(), "w+");
			//fwrite(dict, sizeof(uint64_t), dict_size, fp_filter);
			//fclose(fp_filter);
			//free(dict);
			double t1 = get_sec();
#ifdef Timer_inner
			cerr << "the time of generate the bloom dictionary and hash_map_arr is: " << t1 - t0 << endl;
#endif
			size_t hash_number = hash_map_arr.size();
			size_t total_size = 0;
			uint64_t* hash_arr = (uint64_t*)malloc(hash_number * sizeof(uint64_t));
			uint32_t* hash_size_arr = (uint32_t*)malloc(hash_number * sizeof(uint32_t));
			FILE* fp_dict = fopen(dictFile.c_str(), "w+");
			if(!fp_dict){
				cerr << "ERROR: transSketches, cannot open dictFile: " << dictFile << endl;
				exit(1);
			}
			size_t cur_id = 0;
			for(auto x : hash_map_arr){
				hash_arr[cur_id] = x.first;
				fwrite(x.second.data(), sizeof(uint32_t), x.second.size(), fp_dict);
				hash_size_arr[cur_id] = x.second.size();
				total_size += x.second.size();
				cur_id++;
			}
			cerr << "the total size is: " << total_size << endl;
			fclose(fp_dict);
			double t2 = get_sec();
#ifdef Timer_inner
			cerr << "the time of writing dictFile is: " << t2 - t1 << endl;
#endif

			FILE* fp_index = fopen(indexFile.c_str(), "w+");
			if(!fp_index){
				cerr << "ERROR: transSketches, cannot open indexFile: " << indexFile << endl;
				exit(1);
			}
			fwrite(&hash_number, sizeof(size_t), 1, fp_index);
			fwrite(hash_arr, sizeof(uint64_t), hash_number, fp_index);
			fwrite(hash_size_arr, sizeof(uint32_t), hash_number, fp_index);
			fclose(fp_index);
			double t3 = get_sec();
#ifdef Timer_inner
			cerr << "the time of writing indexFile is: " << t3 - t2 << endl;
#endif
		}
		else{
			// Sparse phmap avoids the ~6 GB dense-array allocation that
			// vector<vector<uint32_t>>(1<<28) would require.
			phmap::flat_hash_map<uint32_t, vector<uint32_t>> hash_map_arr;
			for(size_t i = 0; i < sketches.size(); i++){
				for(size_t j = 0; j < sketches[i].hashList.size(); j++){
					auto [it, _] = hash_map_arr.try_emplace(sketches[i].hashList[j]);
					it->second.push_back(static_cast<uint32_t>(i));
				}
			}
			size_t   hash_number   = hash_map_arr.size();
			size_t   total_size    = 0;
			uint32_t* hash_arr     = new uint32_t[hash_number];
			uint32_t* hash_size_arr= new uint32_t[hash_number];

			FILE* fp_dict = fopen(dictFile.c_str(), "w+");
			if(!fp_dict){ cerr << "ERROR: transSketches, cannot open dictFile: " << dictFile << endl; exit(1); }
			size_t cur_id = 0;
			for(auto& x : hash_map_arr){
				hash_arr[cur_id]      = x.first;
				fwrite(x.second.data(), sizeof(uint32_t), x.second.size(), fp_dict);
				hash_size_arr[cur_id] = static_cast<uint32_t>(x.second.size());
				total_size           += x.second.size();
				cur_id++;
			}
			fclose(fp_dict);

			// Sparse index: hash_number | hash_arr(uint32_t×N) | hash_size_arr(uint32_t×N)
			FILE* fp_index = fopen(indexFile.c_str(), "w+");
			if(!fp_index){ cerr << "ERROR: transSketches, cannot open indexFile: " << indexFile << endl; exit(1); }
			fwrite(&hash_number,    sizeof(size_t),   1,            fp_index);
			fwrite(hash_arr,        sizeof(uint32_t),  hash_number,  fp_index);
			fwrite(hash_size_arr,   sizeof(uint32_t),  hash_number,  fp_index);
			fclose(fp_index);
			delete[] hash_arr;
			delete[] hash_size_arr;
			cerr << "transSketches(32): unique hashes = " << hash_number
			     << "  total_size = " << total_size << endl;
		}

		//cerr << "the hashSize is: " << hashSize << endl;
		//cerr << "the totalIndex is: " << totalIndex << endl;

		cerr << "Finish trans"<< endl;
	}


	void printInfos(vector<Sketch::Kssd*>& sketches, string outputFile){
		FILE * fp = fopen(outputFile.c_str(), "w+");
		fprintf(fp, "the number of sketches are: %lu\n", sketches.size());
		for(size_t i = 0; i < sketches.size(); i++){
			fprintf(fp, "%s\t%lu\n", sketches[i]->fileName.c_str(), sketches[i]->storeHashes().size());
		}
		fclose(fp);
	}

	void printSketches(vector<Sketch::Kssd*>& sketches, string outputFile){
		FILE * fp = fopen(outputFile.c_str(), "w+");
		fprintf(fp, "the number of sketches are: %lu\n", sketches.size());
		for(size_t i = 0; i < sketches.size(); i++){
			fprintf(fp, "%s\t%lu\n", sketches[i]->fileName.c_str(), sketches[i]->storeHashes().size());
			for(size_t j = 0; j < sketches[i]->storeHashes().size(); j++){
				fprintf(fp, "%u\t", sketches[i]->storeHashes()[j]);
				if(j % 10 == 9) fprintf(fp, "\n");
			}
			fprintf(fp, "\n");
		}
		fclose(fp);
	}

	//bool sketchFastaFile(string inputFile, bool isQuery, int numThreads, kssd_parameter_t parameter, vector<sketch_t>& sketches, sketchInfo_t& info, string outputFile) {
	//    //cerr << "run the sketchFastaFile " << endl;
	//    int half_k = parameter.half_k;
	//    int half_subk = parameter.half_subk;
	//    int drlevel = parameter.drlevel;
	//    int rev_add_move = parameter.rev_add_move;
	//    int half_outctx_len = parameter.half_outctx_len;
	//    int* shuffled_dim = parameter.shuffled_dim;
	//    int dim_start = parameter.dim_start;
	//    int dim_end = parameter.dim_end;
	//    int kmer_size = parameter.kmer_size;
	//    uint64_t tupmask = parameter.tupmask;
	//    uint64_t undomask0 = parameter.undomask0;
	//    uint64_t undomask1 = parameter.undomask1;
	//    uint64_t domask = parameter.domask;
	//
	//    bool use64 = half_k - drlevel > 8 ? true : false;
	//
	//    int dim_size = 1 << 4 * (half_k - half_outctx_len);
	//    robin_hood::unordered_map<uint32_t, int> shuffled_map;
	//    for (int t = 0; t < dim_size; t++) {
	//        if (shuffled_dim[t] < dim_end && shuffled_dim[t] >= dim_start) {
	//            shuffled_map.insert({t, shuffled_dim[t]});
	//        }
	//    }
	//
	//    ifstream fs(inputFile);
	//    if (!fs) {
	//        err(errno, "cannot open the inputFile: %s\n", inputFile.c_str());
	//    }
	//    vector<fileInfo_t> fileList;
	//    uint64_t totalSize = 0;
	//    string fileName;
	//    while (getline(fs, fileName)) {
	//        struct stat cur_stat;
	//        stat(fileName.c_str(), &cur_stat);
	//        uint64_t curSize = cur_stat.st_size;
	//        totalSize += curSize;
	//        fileInfo_t tmpF;
	//        tmpF.fileName = fileName;
	//        tmpF.fileSize = curSize;
	//        fileList.push_back(tmpF);
	//    }
	//    std::sort(fileList.begin(), fileList.end(), cmpFile);
	//
	//    // All files are considered small files now, so no need for big/small file differentiation
	//    int small_file_number = fileList.size();
	//    int process_bar_size = get_progress_bar_size(small_file_number);
	//    cerr << "=====total small files: " << small_file_number << endl;
	//
	//    #pragma omp parallel for num_threads(numThreads) schedule(dynamic)
	//    for (size_t t = 0; t < small_file_number; t++) {
	//        //int tid = omp_get_thread_num();
	//        sketch_t tmpSketch;
	//        gzFile fp1;
	//        kseq_t* ks1;
	//        fp1 = gzopen(fileList[t].fileName.c_str(), "r");
	//        if (fp1 == NULL) {
	//            err(errno, "cannot open the genome file: %s\n", fileList[t].fileName.c_str());
	//        }
	//        ks1 = kseq_init(fp1);
	//        uint64_t totalLength = 0;
	//        tmpSketch.fileName = fileList[t].fileName;
	//
	//        unordered_set<uint32_t> hashValueSet;
	//        unordered_set<uint64_t> hashValueSet64;
	//        while (1) {
	//            int length = kseq_read(ks1);
	//            if (length < 0) {
	//                break;
	//            }
	//            totalLength += length;
	//            string name("noName");
	//            string comment("noComment");
	//            if (ks1->name.s != NULL) name = ks1->name.s;
	//            if (ks1->comment.s != NULL) comment = ks1->comment.s;
	//
	//            uint64_t tuple = 0LLU, rvs_tuple = 0LLU, uni_tuple, dr_tuple, pfilter;
	//            int base = 1;
	//            for (int i = 0; i < length; i++) {
	//                char ch = ks1->seq.s[i];
	//                int basenum = BaseMap[(int)ch];
	//                if (basenum != -1) {
	//                    tuple = ((tuple << 2) | basenum) & tupmask;
	//                    rvs_tuple = (rvs_tuple >> 2) + (((uint64_t)basenum ^ 3LLU) << rev_add_move);
	//                    base++;
	//                } else {
	//                    base = 1;
	//                }
	//                if (base > kmer_size) {
	//                    uni_tuple = tuple < rvs_tuple ? tuple : rvs_tuple;
	//                    int dim_id = (uni_tuple & domask) >> (half_outctx_len * 2);
	//
	//                    if (shuffled_map.count(dim_id) == 0) {
	//                        continue;
	//                    }
	//                    pfilter = shuffled_map[dim_id];
	//                    pfilter -= dim_start;
	//                    dr_tuple = (((uni_tuple & undomask0) | ((uni_tuple & undomask1) << (kmer_size * 2 - half_outctx_len * 4))) >> (drlevel * 4)) | pfilter;
	//
	//                    if (use64)
	//                        hashValueSet64.insert(dr_tuple);
	//                    else
	//                        hashValueSet.insert(dr_tuple);
	//                }
	//            }
	//        }
	//
	//        vector<uint32_t> hashArr;
	//        vector<uint64_t> hashArr64;
	//        if (use64) {
	//            for (auto x : hashValueSet64) {
	//                hashArr64.push_back(x);
	//            }
	//            tmpSketch.storeHashes64() = hashArr64;
	//        } else {
	//            for (auto x : hashValueSet) {
	//                hashArr.push_back(x);
	//            }
	//            tmpSketch.storeHashes() = hashArr;
	//        }
	//
	//        tmpSketch.id = t;
	//        gzclose(fp1);
	//        kseq_destroy(ks1);
	//
	//        #pragma omp critical
	//        {
	//            sketches.push_back(tmpSketch);
	//            if (t % process_bar_size == 0) {
	//                cerr << "finished sketching: " << t << " genomes" << endl;
	//            }
	//        }
	//    }
	//
	//    //std::sort(sketches.begin(), sketches.end(), cmpSketch);
	//
	//    if (!isSketchFile(outputFile)) {
	//        outputFile = outputFile + ".sketch";
	//    }
	//
	//    info.half_k = half_k;
	//    info.half_subk = half_subk;
	//    info.drlevel = drlevel;
	//    info.id = (half_k << 8) + (half_subk << 4) + drlevel;
	//    info.genomeNumber = sketches.size();
	//    saveSketches(sketches, info, outputFile);
	//    cerr << "save the sketches into: " << outputFile << endl;
	//
	//    if (!isQuery) {
	//        double tstart = get_sec();
	//        string dictFile = outputFile + ".dict";
	//        string indexFile = outputFile + ".index";
	//        transSketches(sketches, info, dictFile, indexFile, numThreads);
	//        double tend = get_sec();
	//        cerr << "===============the time of transSketches is: " << tend - tstart << endl;
	//    }
	//
	//    return true;
	//}
	//

	//kssd_parameter_t Kssd::initParameter(int half_k, int half_subk, int drlevel, int * shuffled_dim){
	//		// init kssd parameters
	//		if(half_subk - drlevel < 3){
	//			err(errno, "the half_subk -drlevel should at least 3\n current half_subk and drlevel aare: %d and %d respectively", half_subk, drlevel);
	//		}
	//		kssd_parameter_t parameter;
	//		parameter.half_k = half_k;
	//		parameter.half_subk = half_subk;
	//		parameter.drlevel = drlevel;
	//		int half_outctx_len = half_k - half_subk;
	//		parameter.half_outctx_len = half_outctx_len;
	//		parameter.rev_add_move = 4 * half_k - 2;
	//		parameter.kmer_size = 2 * half_k;
	//
	//		int dim_end = 1 << 4 * (half_subk - drlevel);
	//		parameter.dim_start = 0;
	//		//parameter.dim_end = MIN_SUBCTX_DIM_SMP_SZ;
	//		parameter.dim_end = dim_end;
	//		//unsigned int hashSize = get_hashSize(half_k, drlevel);
	//		unsigned int hashSize = 2000;
	//		parameter.hashSize = hashSize;
	//		parameter.hashLimit = hashSize * LD_FCTR;
	//		parameter.shuffled_dim = shuffled_dim;
	//
	//		//int component_num = half_k - drlevel > COMPONENT_SZ ? 1LU << 4 * (half_k - drlevel - COMPONENT_SZ) : 1;
	//		int comp_bittl = 64 - 4 * half_k;
	//		//cout << "the comp_bittl is: " << comp_bittl << endl;
	//
	//		uint64_t tupmask = _64MASK >> comp_bittl;
	//		uint64_t domask = (tupmask >> (4 * half_outctx_len)) << (2 * half_outctx_len);
	//		uint64_t undomask = (tupmask ^ domask) & tupmask;
	//		uint64_t undomask1 = undomask &	(tupmask >> ((half_k + half_subk) * 2));
	//		uint64_t undomask0 = undomask ^ undomask1;
	//		parameter.domask = domask;
	//		parameter.tupmask = tupmask;
	//		parameter.undomask1 = undomask1;
	//		parameter.undomask0 = undomask0;
	//		int shuffle_dim_size = 1 << (4 * half_subk);
	//		//printf("the tupmask is: %lx\n", tupmask);
	//		//printf("the domask is: %lx\n", domask);
	//		//printf("the undomask0 is: %lx\n", undomask0);
	//		//printf("the undomask1 is: %lx\n", undomask1);
	//
	//		return parameter;
	//	}

	//Kssd::Kssd(int half_k, int half_subk, int drlevel, int* shuffled_dim)
	//    : half_k_(half_k), half_subk_(half_subk), drlevel_(drlevel), shuffled_dim_(shuffled_dim),
	//      dim_size_(1 << (4 * half_subk)), use64_((half_k - drlevel) > 8) {
	//    // 初始化 shuffled_map
	//    for (int t = 0; t < dim_size_; t++) {
	//        if (shuffled_dim[t] < (1 << (4 * (half_subk - drlevel))) && shuffled_dim[t] >= 0) { // 确保 dim_start = 0
	//            shuffled_map[t] = shuffled_dim[t];
	//        }
	//    }
	//}



	//Kssd::Kssd(int half_k, int half_subk, int drlevel, int* shuffled_dim, int dim_size) {
	//    // 初始化参数
	//    this->half_k = half_k;
	//    this->half_subk = half_subk;
	//    this->drlevel = drlevel;
	//    this->shuffled_dim = shuffled_dim;
	//    this->dim_size = dim_size;
	//
	//    // 调用 initParameter 来初始化 kssd_parameter_t
	//    parameter = initParameter(half_k, half_subk, drlevel, shuffled_dim);
	//
	//    // 填充 shuffled_map
	//    for (int t = 0; t < dim_size; t++) {
	//        if (shuffled_dim[t] < parameter.dim_end && shuffled_dim[t] >= parameter.dim_start) {
	//            shuffled_map.insert({t, shuffled_dim[t]});
	//            std::cout << "Inserted into shuffled_map: " << t << " -> " << shuffled_dim[t] << std::endl;
	//        }
	//    }
	//}

	// 封装的 update 方法
	//	void Kssd::update(char* seq) {
	//		uint64_t tuple = 0LLU, rvs_tuple = 0LLU, uni_tuple, dr_tuple, pfilter;
	//		int base = 1;
	//
	//		// 处理 ks1->seq.s 中的每个字符
	//		for (int i = 0; i < strlen(seq); i++) {
	//			char ch = seq[i];
	//			int basenum = BaseMap[(int)ch];
	//
	//			// 检查字符是否有效
	//			if (basenum != -1) {
	//				tuple = ((tuple << 2) | basenum) & parameter.tupmask;
	//				rvs_tuple = (rvs_tuple >> 2) + (((uint64_t)basenum ^ 3LLU) << parameter.rev_add_move);
	//				base++;
	//			} else {
	//				base = 1;
	//			}
	//
	//			if (base > parameter.kmer_size) {
	//				uni_tuple = tuple < rvs_tuple ? tuple : rvs_tuple;
	//				int dim_id = (uni_tuple & parameter.domask) >> (parameter.half_outctx_len * 2);
	//
	//				// 如果 dim_id 在 shuffled_map 中
	//				if (shuffled_map.count(dim_id) == 0) {
	//					continue;
	//				}
	//
	//				// 获取 pfilter 并更新 dr_tuple
	//				pfilter = shuffled_map[dim_id];
	//				pfilter -= parameter.dim_start;
	//				dr_tuple = (((uni_tuple & parameter.undomask0) |
	//							((uni_tuple & parameter.undomask1) << (parameter.kmer_size * 2 - parameter.half_outctx_len * 4))) >>
	//						(parameter.drlevel * 4)) |
	//					pfilter;
	//				// 其他处理逻辑，如插入哈希表等
	//				// std::cout << "dr_tuple: " << dr_tuple << std::endl;
	//				if (use64) {
	//					hashValueSet64.insert(dr_tuple);
	//				} else {
	//					hashValueSet.insert(dr_tuple);
	//				}
	//
	//			}
	//		}
	//	}


	//std::tuple<int, int, int, std::unique_ptr<int[]>> read_shuffled_file(std::string filepath){
	std::tuple<int, int, int, int*> read_shuffled_file(std::string filepath){


		dim_shuffle_t* shuffled_info = read_shuffle_dim(filepath);
		if (!shuffled_info) {
			std::cerr << "cant read shuffle_file" << std::endl;
			return std::make_tuple(-1, -1, -1, nullptr);
		}
		int half_k = shuffled_info->dim_shuffle_stat.k;
		int half_subk = shuffled_info->dim_shuffle_stat.subk;
		int drlevel = shuffled_info->dim_shuffle_stat.drlevel;
		// Transfer ownership of the malloc-allocated table to kssd_parameter_t.
		int* shuffled_dim_ptr = shuffled_info->shuffled_dim;
		std::free(shuffled_info);
		return std::make_tuple(half_k, half_subk, drlevel, shuffled_dim_ptr);

	}

    std::shared_ptr<const kssd_parameter_t> getKssdParameters(
        int half_k, int half_subk, int drlevel) {
        static std::mutex mutex;
        static std::map<std::tuple<int, int, int>,
                        std::weak_ptr<const kssd_parameter_t>> cache;
        const std::lock_guard<std::mutex> guard(mutex);
        const auto key = std::make_tuple(half_k, half_subk, drlevel);
        auto& entry = cache[key];
        if (auto parameters = entry.lock()) return parameters;
        auto parameters = std::make_shared<const kssd_parameter_t>(
            half_k, half_subk, drlevel);
        entry = parameters;
        return parameters;
    }

    void Kssd::ensureSorted() const {
        if (!sorted_dirty_) return;
        if (use64) {
            hashList64.assign(hashSet64.begin(), hashSet64.end());
            std::sort(hashList64.begin(), hashList64.end());
        } else {
            hashList.assign(hashSet.begin(), hashSet.end());
            std::sort(hashList.begin(), hashList.end());
        }
        sorted_dirty_ = false;
    }

	int Kssd::get_half_k() const{
		return half_k_;
	}

	int Kssd::get_half_subk() const{
		return half_subk_;
	}
	int Kssd::get_drlevel() const{
		return drlevel_;
	}

    void Kssd::loadHashes64(std::vector<uint64_t> hashes) {
        if (sealed_) throw std::logic_error("Kssd::loadHashes64 called after finalize");
        std::sort(hashes.begin(), hashes.end());
        hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
        hashList64 = std::move(hashes);
        hashSet64.clear();
        build_set_ready_ = false;
        sorted_dirty_ = false;
    }

    void Kssd::loadHashes(std::vector<uint32_t> hashes) {
        if (sealed_) throw std::logic_error("Kssd::loadHashes called after finalize");
        std::sort(hashes.begin(), hashes.end());
        hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
        hashList = std::move(hashes);
        hashSet.clear();
        build_set_ready_ = false;
        sorted_dirty_ = false;
    }

    void Kssd::update(const char* sequence) {
        if (!sequence) throw std::invalid_argument("Kssd::update sequence must not be null");
        update(sequence, std::strlen(sequence));
        // Preserve direct access to the historical public hashList fields.
        ensureSorted();
    }

    void Kssd::update(const char* sequence, size_t length) {
        if (sealed_) throw std::logic_error("Kssd::update called after finalize");
        if (!sequence) throw std::invalid_argument("Kssd::update sequence must not be null");
        if (length < static_cast<size_t>(kmer_size)) return;
        if (!build_set_ready_) {
            if (use64) hashSet64.insert(hashList64.begin(), hashList64.end());
            else hashSet.insert(hashList.begin(), hashList.end());
            build_set_ready_ = true;
        }
        KssdBuild::Stream stream(*params_ptr_, KssdBuild::Lookup::Automatic, drlevel_);
        // Reserve once, not once per contig. The set retains capacity and grows
        // only when distinct admitted tuples require it.
        const size_t estimate = std::min<size_t>(65536,
            static_cast<size_t>((length - kmer_size + 1) * admissionProbability()) + 64);
        if (use64) {
            if (!hashSet64.capacity()) hashSet64.reserve(estimate);
            stream.append(sequence, length, [&](uint64_t hash) {
                if (hashSet64.insert(hash).second) sorted_dirty_ = true;
            });
        } else {
            if (!hashSet.capacity()) hashSet.reserve(estimate);
            stream.append(sequence, length, [&](uint64_t hash) {
                if (hashSet.insert(static_cast<uint32_t>(hash)).second) sorted_dirty_ = true;
            });
        }
    }

    void Kssd::finalize() {
        if (sealed_) return;
        ensureSorted();
        if (use64) hashList64.shrink_to_fit();
        else hashList.shrink_to_fit();
        phmap::flat_hash_set<uint64_t>().swap(hashSet64);
        phmap::flat_hash_set<uint32_t>().swap(hashSet);
        sealed_ = true;
    }

    double Kssd::cardinality() const {
        ensureSorted();
        const size_t retained = use64 ? hashList64.size() : hashList.size();
        return static_cast<double>(retained) / admissionProbability();
    }

	double Kssd::admissionProbability() const {
		const double admitted = static_cast<double>(dim_end - dim_start);
		const double dimensions = static_cast<double>(
			UINT64_C(1) << (4 * half_subk_));
		return admitted / dimensions;
	}

	Rank::RankMetadata Kssd::metadata() const {
		Rank::RankMetadata meta;
		meta.backend = Rank::Backend::KSSD;
		meta.hash_profile = Rank::HashProfile::Murmur3Fmix64V1;
		meta.weight_semantics = Rank::WeightSemantics::UnweightedSet;
		meta.resolution_kind = Rank::ResolutionKind::KssdDrLevel;
		meta.fingerprint_bits = 64;
		meta.kmer_size = static_cast<uint16_t>(kmer_size);
		meta.resolution = static_cast<uint32_t>(drlevel_);
		meta.seed = seed_;
		const uint64_t shape =
			(static_cast<uint64_t>(half_k_) << 32) |
			static_cast<uint32_t>(half_subk_);
		meta.parameter_fingerprint = Rank::RankStream::fmix64(
			params_ptr_->shuffle_fingerprint ^ shape,
			UINT64_C(0x6b7373642d72736b));
		return meta;
	}

	Kssd Kssd::project(int target_drlevel) const {
        ensureSorted();
		if (target_drlevel < drlevel_)
			throw std::invalid_argument(
				"Kssd::project cannot reconstruct a denser drlevel");
		if (half_subk_ - target_drlevel < 3)
			throw std::invalid_argument(
				"Kssd::project requires half_subk - target_drlevel >= 3");

		const bool same_resolution = target_drlevel == drlevel_;
		Kssd projected(params_ptr_, seed_);
		projected.drlevel_ = target_drlevel;
		projected.dim_end = 1 << (4 * (half_subk_ - target_drlevel));
		projected.use64 = (half_k_ - target_drlevel) > 8;

		if (same_resolution) {
			projected.hashList = hashList;
			projected.hashList64 = hashList64;
			return projected;
		}

		const int source_rank_bits = 4 * (half_subk_ - drlevel_);
		const int target_rank_bits = 4 * (half_subk_ - target_drlevel);
		const uint64_t source_rank_mask =
			(UINT64_C(1) << source_rank_bits) - 1;
		const uint64_t target_rank_limit =
			UINT64_C(1) << target_rank_bits;

		auto append_projected = [&](uint64_t reduced_tuple) {
			const uint64_t dimension_rank =
				reduced_tuple & source_rank_mask;
			if (dimension_rank >= target_rank_limit) return;
			const uint64_t outer_context =
				reduced_tuple >> source_rank_bits;
			const uint64_t target_tuple =
				(outer_context << target_rank_bits) | dimension_rank;
			if (projected.use64)
				projected.hashList64.push_back(target_tuple);
			else
				projected.hashList.push_back(static_cast<uint32_t>(target_tuple));
		};

		if (use64) {
			if (projected.use64) projected.hashList64.reserve(hashList64.size());
			else projected.hashList.reserve(hashList64.size());
			for (const uint64_t reduced_tuple : hashList64)
				append_projected(reduced_tuple);
		} else {
			projected.hashList.reserve(hashList.size());
			for (const uint32_t reduced_tuple : hashList)
				append_projected(reduced_tuple);
		}
		return projected;
	}

    Kssd Kssd::merge(const Kssd& other) const {
        metadata().requireSameFamily(other.metadata(), "Kssd::merge", true);
        const int common = std::max(drlevel_, other.drlevel_);
        Kssd result = project(common);
        Kssd right = other.project(common);
        if (result.use64) {
            std::vector<uint64_t> merged;
            merged.reserve(result.hashList64.size() + right.hashList64.size());
            std::set_union(result.hashList64.begin(), result.hashList64.end(),
                           right.hashList64.begin(), right.hashList64.end(),
                           std::back_inserter(merged));
            result.hashList64 = std::move(merged);
        } else {
            std::vector<uint32_t> merged;
            merged.reserve(result.hashList.size() + right.hashList.size());
            std::set_union(result.hashList.begin(), result.hashList.end(),
                           right.hashList.begin(), right.hashList.end(),
                           std::back_inserter(merged));
            result.hashList = std::move(merged);
        }
        result.finalize();
        return result;
    }

	vector<uint32_t> Kssd::storeHashes(){
		return getHashes();
	}

	vector<uint64_t> Kssd::storeHashes64(){
		return getHashes64();
	}


	// ── SIMD sorted-set intersection helpers ────────────────────────────────
	// Both arrays must be sorted ascending (guaranteed by ordered getters/finalize).
	// Variable-length version, with an optional necessary intersection count.
	// Mirrors FastKMV::jaccard()'s rotational block-compare strategy.

	static int kssd_intersect64(const uint64_t* __restrict__ a, int sa,
	                             const uint64_t* __restrict__ b, int sb, uint64_t need)
	{
		int ia = 0, ib = 0;
		int64_t common = 0;

#if defined(__AVX512F__)
		{
			const int W    = 8;
			const int st_a = (sa / W) * W;
			const int st_b = (sb / W) * W;

			if (st_a > 0 && st_b > 0) {
				__m512i sv0 = _mm512_set_epi64(0,7,6,5,4,3,2,1);
				__m512i sv1 = _mm512_set_epi64(1,0,7,6,5,4,3,2);
				__m512i sv2 = _mm512_set_epi64(2,1,0,7,6,5,4,3);
				__m512i sv3 = _mm512_set_epi64(3,2,1,0,7,6,5,4);
				__m512i sv4 = _mm512_set_epi64(4,3,2,1,0,7,6,5);
				__m512i sv5 = _mm512_set_epi64(5,4,3,2,1,0,7,6);
				__m512i sv6 = _mm512_set_epi64(6,5,4,3,2,1,0,7);

				while (ia < st_a && ib < st_b) {
					__m512i va = _mm512_loadu_si512(a + ia);
					__m512i vb = _mm512_loadu_si512(b + ib);

					const uint64_t a_max = a[ia + W - 1];
					const uint64_t b_max = b[ib + W - 1];
					ia += (a_max <= b_max) * W;
					ib += (a_max >= b_max) * W;

					__mmask8 cmpA = _mm512_cmpeq_epu64_mask(va, vb)
					              | _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv0, vb))
					              | _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv1, vb))
					              | _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv2, vb));
					__mmask8 cmpB = _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv3, vb))
					              | _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv4, vb))
					              | _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv5, vb))
					              | _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv6, vb));
					common += _mm_popcnt_u64(cmpA | cmpB);
					if (need > 0 && static_cast<uint64_t>(common) +
					    static_cast<uint64_t>(std::min(sa - ia, sb - ib)) < need) return 0;
				}
			}
		}
#elif defined(__AVX2__)
		{
			const int W    = 4;
			const int st_a = (sa / W) * W;
			const int st_b = (sb / W) * W;

			while (ia < st_a && ib < st_b) {
				__m256i va = _mm256_loadu_si256((const __m256i*)(a + ia));
				__m256i vb = _mm256_loadu_si256((const __m256i*)(b + ib));

				const uint64_t a_max = a[ia + W - 1];
				const uint64_t b_max = b[ib + W - 1];
				ia += (a_max <= b_max) * W;
				ib += (a_max >= b_max) * W;

				__m256i combined =
					_mm256_or_si256(
						_mm256_or_si256(_mm256_cmpeq_epi64(va, vb),
						                _mm256_cmpeq_epi64(va, _mm256_permute4x64_epi64(vb, 0x39))),
						_mm256_or_si256(_mm256_cmpeq_epi64(va, _mm256_permute4x64_epi64(vb, 0x4E)),
						                _mm256_cmpeq_epi64(va, _mm256_permute4x64_epi64(vb, 0x93))));
				common += _mm_popcnt_u32(
					static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(combined))));
				if (need > 0 && static_cast<uint64_t>(common) +
				    static_cast<uint64_t>(std::min(sa - ia, sb - ib)) < need) return 0;
			}
		}
#endif
		// scalar remainder (also the whole loop in portable builds)
		unsigned checks = 0;
		while (ia < sa && ib < sb) {
			if      (a[ia] < b[ib]) ++ia;
			else if (a[ia] > b[ib]) ++ib;
			else { ++common; ++ia; ++ib; }
			if (need > 0 && (++checks & 31) == 0 &&
			    static_cast<uint64_t>(common) +
			    static_cast<uint64_t>(std::min(sa - ia, sb - ib)) < need) return 0;
		}
		return static_cast<int>(common);
	}

	// Rotation permutation indices for 16-wide uint32_t (rotations 1..15).
	// File-scope so the compiler can guarantee 64-byte alignment for
	// _mm512_load_si512, which requires it.
#if defined(__AVX512F__) && defined(__AVX512BW__)
	static const int32_t kssd_ridx32[15][16] __attribute__((aligned(64))) = {
				{ 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15, 0},
				{ 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15, 0, 1},
				{ 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15, 0, 1, 2},
				{ 4, 5, 6, 7, 8, 9,10,11,12,13,14,15, 0, 1, 2, 3},
				{ 5, 6, 7, 8, 9,10,11,12,13,14,15, 0, 1, 2, 3, 4},
				{ 6, 7, 8, 9,10,11,12,13,14,15, 0, 1, 2, 3, 4, 5},
				{ 7, 8, 9,10,11,12,13,14,15, 0, 1, 2, 3, 4, 5, 6},
				{ 8, 9,10,11,12,13,14,15, 0, 1, 2, 3, 4, 5, 6, 7},
				{ 9,10,11,12,13,14,15, 0, 1, 2, 3, 4, 5, 6, 7, 8},
				{10,11,12,13,14,15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
				{11,12,13,14,15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10},
				{12,13,14,15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11},
				{13,14,15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12},
			{14,15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13},
			{15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14},
	};
#endif

	// 32-bit path: 16-wide AVX-512 or 8-wide AVX2
	static int kssd_intersect32(const uint32_t* __restrict__ a, int sa,
	                             const uint32_t* __restrict__ b, int sb, uint64_t need)
	{
		int ia = 0, ib = 0;
		int64_t common = 0;

#if defined(__AVX512F__) && defined(__AVX512BW__)
		{
			__m512i sv[15];
			for (int r = 0; r < 15; r++)
				sv[r] = _mm512_load_si512((const __m512i*)kssd_ridx32[r]);

			const int W    = 16;
			const int st_a = (sa / W) * W;
			const int st_b = (sb / W) * W;

			while (ia < st_a && ib < st_b) {
				__m512i va = _mm512_loadu_si512(a + ia);
				__m512i vb = _mm512_loadu_si512(b + ib);

				const uint32_t a_max = a[ia + W - 1];
				const uint32_t b_max = b[ib + W - 1];
				ia += (a_max <= b_max) * W;
				ib += (a_max >= b_max) * W;

				__mmask16 hits = _mm512_cmpeq_epi32_mask(va, vb);
				for (int r = 0; r < 15; r++)
					hits |= _mm512_cmpeq_epi32_mask(va, _mm512_permutexvar_epi32(sv[r], vb));
				common += _mm_popcnt_u32(static_cast<uint32_t>(hits));
				if (need > 0 && static_cast<uint64_t>(common) +
				    static_cast<uint64_t>(std::min(sa - ia, sb - ib)) < need) return 0;
			}
		}
#elif defined(__AVX2__)
		{
			// rotation indices for _mm256_permutevar8x32_epi32:
			// sr_k: dst[i] = src[(i+k) % 8]
			const __m256i sr1 = _mm256_set_epi32(0,7,6,5,4,3,2,1);
			const __m256i sr2 = _mm256_set_epi32(1,0,7,6,5,4,3,2);
			const __m256i sr3 = _mm256_set_epi32(2,1,0,7,6,5,4,3);
			const __m256i sr4 = _mm256_set_epi32(3,2,1,0,7,6,5,4);
			const __m256i sr5 = _mm256_set_epi32(4,3,2,1,0,7,6,5);
			const __m256i sr6 = _mm256_set_epi32(5,4,3,2,1,0,7,6);
			const __m256i sr7 = _mm256_set_epi32(6,5,4,3,2,1,0,7);

			const int W    = 8;
			const int st_a = (sa / W) * W;
			const int st_b = (sb / W) * W;

			while (ia < st_a && ib < st_b) {
				__m256i va = _mm256_loadu_si256((const __m256i*)(a + ia));
				__m256i vb = _mm256_loadu_si256((const __m256i*)(b + ib));

				const uint32_t a_max = a[ia + W - 1];
				const uint32_t b_max = b[ib + W - 1];
				ia += (a_max <= b_max) * W;
				ib += (a_max >= b_max) * W;

				__m256i combined = _mm256_or_si256(
					_mm256_or_si256(
						_mm256_or_si256(_mm256_cmpeq_epi32(va, vb),
						                _mm256_cmpeq_epi32(va, _mm256_permutevar8x32_epi32(vb, sr1))),
						_mm256_or_si256(_mm256_cmpeq_epi32(va, _mm256_permutevar8x32_epi32(vb, sr2)),
						                _mm256_cmpeq_epi32(va, _mm256_permutevar8x32_epi32(vb, sr3)))),
					_mm256_or_si256(
						_mm256_or_si256(_mm256_cmpeq_epi32(va, _mm256_permutevar8x32_epi32(vb, sr4)),
						                _mm256_cmpeq_epi32(va, _mm256_permutevar8x32_epi32(vb, sr5))),
						_mm256_or_si256(_mm256_cmpeq_epi32(va, _mm256_permutevar8x32_epi32(vb, sr6)),
						                _mm256_cmpeq_epi32(va, _mm256_permutevar8x32_epi32(vb, sr7)))));
				// _mm256_movemask_ps: 1 bit per 32-bit lane → 8-bit mask
				common += _mm_popcnt_u32(
					static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(combined))));
				if (need > 0 && static_cast<uint64_t>(common) +
				    static_cast<uint64_t>(std::min(sa - ia, sb - ib)) < need) return 0;
			}
		}
#endif
		// scalar remainder (also the whole loop in portable builds)
		unsigned checks = 0;
		while (ia < sa && ib < sb) {
			if      (a[ia] < b[ib]) ++ia;
			else if (a[ia] > b[ib]) ++ib;
			else { ++common; ++ia; ++ib; }
			if (need > 0 && (++checks & 31) == 0 &&
			    static_cast<uint64_t>(common) +
			    static_cast<uint64_t>(std::min(sa - ia, sb - ib)) < need) return 0;
		}
		return static_cast<int>(common);
	}

	double Kssd::jaccard(Kssd* kssd)
	{
		return jaccard(kssd, 0.0);
	}

    namespace {
    inline int kssdNativeIntersection(const uint64_t* a, int sa,
                                      const uint64_t* b, int sb, uint64_t need) {
        return kssd_intersect64(a, sa, b, sb, need);
    }
    inline int kssdNativeIntersection(const uint32_t* a, int sa,
                                      const uint32_t* b, int sb, uint64_t need) {
        return kssd_intersect32(a, sa, b, sb, need);
    }
    template<class Hash>
    double kssdJaccardNative(const Hash* a, size_t size_a,
                             const Hash* b, size_t size_b, double min_jaccard) {
        if (size_a == 0 || size_b == 0) return 0.0;
        const int sa = static_cast<int>(size_a);
        const int sb = static_cast<int>(size_b);
        const uint64_t total = static_cast<uint64_t>(sa) + sb;
        const uint64_t need = detail::minimumMatchesSetJaccard(min_jaccard, total);
        if (static_cast<uint64_t>(std::min(sa, sb)) < need) return 0.0;
        const int common = kssdNativeIntersection(a, sa, b, sb, need);
        const uint64_t denom = total - common;
        return denom > 0 ? static_cast<double>(common) / denom : 0.0;
    }
    } // namespace

	double Kssd::jaccard(Kssd* kssd, double min_jaccard)
	{
		detail::validateJaccardThreshold(min_jaccard);
		if (kssd == nullptr)
			throw std::invalid_argument("Kssd::jaccard sketch must not be null");
		if (half_k_ != kssd->half_k_ ||
		    half_subk_ != kssd->half_subk_ ||
		    params_ptr_->shuffle_fingerprint !=
		        kssd->params_ptr_->shuffle_fingerprint)
			throw std::invalid_argument(
				"Kssd::jaccard: incompatible KSSD parameters or shuffle table");
		if (drlevel_ != kssd->drlevel_) {
			const int common_drlevel = std::max(drlevel_, kssd->drlevel_);
			Kssd left = project(common_drlevel);
			Kssd right = kssd->project(common_drlevel);
			return left.jaccard(&right, min_jaccard);
		}
		if (use64 != kssd->use64)
			throw std::logic_error(
				"Kssd::jaccard: equal drlevel selected different tuple widths");
        if (use64) {
            const auto& a = getHashes64();
            const auto& b = kssd->getHashes64();
            return kssdJaccardNative(a.data(), a.size(), b.data(), b.size(), min_jaccard);
        } else {
            const auto& a = getHashes();
            const auto& b = kssd->getHashes();
            return kssdJaccardNative(a.data(), a.size(), b.data(), b.size(), min_jaccard);
        }
    }

    PreparedKssdPairs::PreparedKssdPairs(
        const std::vector<Kssd*>& sketches, double max_distance) {
        detail::validateDistanceThreshold(max_distance);
        views_.reserve(sketches.size());
        Rank::RankMetadata family;
        const Kssd* first = nullptr;
        for (const Kssd* sketch : sketches) {
            if (sketch == nullptr)
                throw std::invalid_argument("PreparedKssdPairs received null");
            if (!sketch->isSealed())
                throw std::invalid_argument("PreparedKssdPairs requires finalized sketches");
            const auto meta = sketch->metadata();
            if (views_.empty()) {
                first = sketch;
                family = meta;
                use64_ = sketch->get_half_k() - sketch->get_drlevel() > 8;
                kmer_size_ = 2 * sketch->get_half_k();
                min_jaccard_ = max_distance >= 1.0 ? 0.0 :
                    detail::minimumJaccardForMashDistance(max_distance, kmer_size_);
            } else {
                // Retain the ordinary API's exact parameter checks as well
                // as the common metadata contract, without hashing away the
                // original half-k/sub-k/shuffle comparisons.
                if (first->get_half_k() != sketch->get_half_k() ||
                    first->get_half_subk() != sketch->get_half_subk() ||
                    first->get_drlevel() != sketch->get_drlevel() ||
                    first->getShuffleFingerprint() != sketch->getShuffleFingerprint())
                    throw std::invalid_argument("PreparedKssdPairs requires identical KSSD parameters and shuffle");
                family.requireSameFamily(meta, "PreparedKssdPairs");
            }
            if (use64_) {
                const auto& values = sketch->getHashes64();
                views_.push_back({values.data(), nullptr, values.size()});
            } else {
                const auto& values = sketch->getHashes();
                views_.push_back({nullptr, values.data(), values.size()});
            }
        }
    }

    double PreparedKssdPairs::jaccard(size_t left, size_t right) const {
        const View& a = views_.at(left);
        const View& b = views_.at(right);
        return use64_
            ? kssdJaccardNative(a.data64, a.size, b.data64, b.size, min_jaccard_)
            : kssdJaccardNative(a.data32, a.size, b.data32, b.size, min_jaccard_);
    }

    double PreparedKssdPairs::distance(size_t left, size_t right) const {
        double distance = 1.0;
        double jaccard_ = jaccard(left, right);
        if (jaccard_ == 0.0 && min_jaccard_ > 0.0)
            return std::numeric_limits<double>::infinity();
        if (jaccard_ == 0.0)
            distance = 1.0;
        else if (jaccard_ == 1.0)
            distance = 0.0;
        else
            distance = -1.0 / (double)kmer_size_ * log((2 * jaccard_) / (1.0 + jaccard_));
        return distance;
    }

	double Kssd::distance(Kssd* kssd)
	{
		return distance(kssd, std::numeric_limits<double>::infinity());
	}

	double Kssd::distance(Kssd* kssd, double max_distance)
	{
		detail::validateDistanceThreshold(max_distance);
		// Preserve the historical distance 1 for zero overlap. Cutoffs >= 1
		// therefore use the complete estimator; genomic cutoffs use pruning.
		const double min_jaccard = max_distance >= 1.0 ? 0.0 :
			detail::minimumJaccardForMashDistance(max_distance, kmer_size);
		double distance = 1.0;
		double jaccard_ = jaccard(kssd, min_jaccard);
		if (jaccard_ == 0.0 && min_jaccard > 0.0)
			return std::numeric_limits<double>::infinity();
		if(jaccard_ == 0.0)
			distance = 1.0;
		else if (jaccard_ == 1.0)
			distance = 0.0;
		else
			distance = -1.0 / (double)kmer_size * log((2 * jaccard_) / (1.0 + jaccard_));
		return distance;
	}





	void index_tridist(vector<KssdLite>& sketches, Sketch::sketchInfo_t& info, string refSketchOut, string outputFile, int kmer_size, double maxDist, int isContainment, int numThreads){

#ifdef Timer
		double t0 = get_sec();
#endif
		string indexFile = refSketchOut + ".index";
		string dictFile = refSketchOut + ".dict";
		bool use64 = info.half_k - info.drlevel > 8 ? true : false;
	phmap::flat_hash_map<uint64_t, vector<uint32_t>> hash_map_arr;
	uint32_t* sketchSizeArr = NULL;
		size_t* offset = NULL;
		uint32_t* indexArr = NULL;
		//uint64_t* dict;
		if(use64)
		{
			cerr << "-----use hash64 in index_tridist() " << endl;
			size_t hash_number;
			FILE* fp_index = fopen(indexFile.c_str(), "rb");
			if(!fp_index){
				cerr << "ERROR: index_tridist(), cannot open index file: " << indexFile << endl;
				exit(1);
			}
			int read_hash_num = fread(&hash_number, sizeof(size_t), 1, fp_index);
			uint64_t * hash_arr = new uint64_t[hash_number];
			uint32_t * hash_size_arr = new uint32_t[hash_number];
			size_t read_hash_arr = fread(hash_arr, sizeof(uint64_t), hash_number, fp_index);
			size_t read_hash_size_arr = fread(hash_size_arr, sizeof(uint32_t), hash_number, fp_index);
			if(read_hash_num != 1 || read_hash_arr != hash_number || read_hash_size_arr != hash_number){
				cerr << "ERROR: index_tridist(), error read hash_number, hash_arr, and hash_size_arr" << endl;
				exit(1);
			}

			fclose(fp_index);

			FILE* fp_dict = fopen(dictFile.c_str(), "rb");
			if(!fp_dict){
				cerr << "ERROR: index_tridist(), cannot open dict file: " << dictFile << endl;
				exit(1);
			}
			uint32_t max_hash_size = 1LLU << 24;
			uint32_t* cur_point = new uint32_t[max_hash_size];
			for(size_t i = 0; i < hash_number; i++){
				uint32_t cur_hash_size = hash_size_arr[i];
				if(cur_hash_size > max_hash_size){
					max_hash_size = cur_hash_size;
					cur_point = new uint32_t[max_hash_size];
				}
				uint32_t hash_size = fread(cur_point, sizeof(uint32_t), cur_hash_size, fp_dict);
				if(hash_size != cur_hash_size){
					cerr << "ERROR: index_tridist(), the read hash number is not equal to the saved hash number information" << endl;
					exit(1);
				}
				vector<uint32_t> cur_genome_arr(cur_point, cur_point + cur_hash_size);
				uint64_t cur_hash = hash_arr[i];
				hash_map_arr.insert({cur_hash, cur_genome_arr});
			}
			delete [] cur_point;
			delete [] hash_arr;
			delete [] hash_size_arr;
			fclose(fp_dict);
		}
		else
		{
			// Read sparse index (written by the new transSketches):
			// hash_number(size_t) | hash_arr(uint32_t×N) | hash_size_arr(uint32_t×N)
			cerr << "-----not use hash64 in index_tridist() (sparse format)" << endl;
			size_t hash_number32;
			FILE* fp_index = fopen(indexFile.c_str(), "rb");
			if(!fp_index){ cerr << "ERROR: index_tridist(), cannot open index file: " << indexFile << endl; exit(1); }
			if(fread(&hash_number32, sizeof(size_t), 1, fp_index) != 1){ cerr << "ERROR: read hash_number" << endl; exit(1); }
			uint32_t* hash_arr32      = new uint32_t[hash_number32];
			uint32_t* hash_size_arr32 = new uint32_t[hash_number32];
			if(fread(hash_arr32,      sizeof(uint32_t), hash_number32, fp_index) != hash_number32 ||
			   fread(hash_size_arr32, sizeof(uint32_t), hash_number32, fp_index) != hash_number32){
				cerr << "ERROR: index_tridist(), error reading index" << endl; exit(1);
			}
			fclose(fp_index);

			FILE* fp_dict = fopen(dictFile.c_str(), "rb");
			if(!fp_dict){ cerr << "ERROR: index_tridist(), cannot open dict file: " << dictFile << endl; exit(1); }
			uint32_t buf_cap = 1 << 20;
			uint32_t* buf = new uint32_t[buf_cap];
			for(size_t i = 0; i < hash_number32; i++){
				uint32_t sz = hash_size_arr32[i];
				if(sz > buf_cap){ buf_cap = sz * 2; delete[] buf; buf = new uint32_t[buf_cap]; }
				if(fread(buf, sizeof(uint32_t), sz, fp_dict) != sz){ cerr << "ERROR: read dict" << endl; exit(1); }
				hash_map_arr.insert({(uint64_t)hash_arr32[i],
				                     vector<uint32_t>(buf, buf + sz)});
			}
			delete[] buf;
			delete[] hash_arr32;
			delete[] hash_size_arr32;
			fclose(fp_dict);
		}

#ifdef Timer
		double t1 = get_sec();
		cerr << "===================time of read index and offset sketch file is: " << t1 - t0 << endl;
#endif
		size_t numRef = sketches.size();

		vector<FILE*> fpArr;
		vector<FILE*> fpIndexArr;
		vector<string> dist_file_list;
		vector<string> dist_index_list;
		//vector<int*> intersectionArr;
		int** intersectionArr = new int*[numThreads];

		string folderPath = outputFile + ".dir";
		string command0 = "mkdir -p " + folderPath;
		int status = system(command0.c_str());
		if(!status){
			cerr << "success create: " << folderPath << endl;
		}

		for(int i = 0; i < numThreads; i++)
		{
			string tmpName = folderPath + '/' + outputFile + '.' + to_string(i);
			dist_file_list.push_back(tmpName);
			FILE * fp0 = fopen(tmpName.c_str(), "w+");
			fpArr.push_back(fp0);

			string tmpIndexName = outputFile + ".index." + to_string(i);
			dist_index_list.push_back(tmpIndexName);
			FILE * fp1 = fopen(tmpIndexName.c_str(), "w+");
			fpIndexArr.push_back(fp1);

			//int * arr = (int*)malloc(numRef * sizeof(int));
			//int* arr = new int[numRef];
			//intersectionArr.push_back(arr);
			intersectionArr[i] = new int[numRef];
		}

		//cerr << "before generate the intersection " << endl;

		int progress_bar_size = get_progress_bar_size(numRef);
		cerr << "=====total: " << numRef << endl;
#pragma omp parallel for num_threads(numThreads) schedule(dynamic)
		for(size_t i = 0; i < numRef; i++){
			string file_name = sketches[i].fileName.c_str();
			vector<uint32_t> sketcharr = sketches[i].hashList;
			//vector<uint64_t> sketcharr64 = sketches[i]->storeHashes64();
			if(i % progress_bar_size == 0) cerr << "=====finish: " << i << endl;
			int tid = omp_get_thread_num();
			fprintf(fpIndexArr[tid], "%s\t%s\n", file_name.c_str(),
			        dist_file_list[tid].c_str());
			memset(intersectionArr[tid], 0, numRef * sizeof(int));
			if(use64){
				for(size_t j = 0; j < sketches[i].hashList64.size(); j++){
					uint64_t hash64 = sketches[i].hashList64[j];
					//if(!(dict[hash64/64] & (0x8000000000000000LLU >> (hash64 % 64))))	continue;
					if(hash_map_arr.count(hash64) == 0) continue;
					//for(auto x : hash_map_arr[hash64])
					for(size_t k = 0; k < hash_map_arr[hash64].size(); k++){
						size_t cur_index = hash_map_arr[hash64][k];
						intersectionArr[tid][cur_index]++;
						//cerr << hash64 << '\t' << cur_index << endl;
					}
				}
			}
			else{
				for(size_t j = 0; j < sketcharr.size(); j++){
					uint32_t hash = sketcharr[j];
					auto it32 = hash_map_arr.find((uint64_t)hash);
					if(it32 == hash_map_arr.end()) continue;
					for(uint32_t cur_index : it32->second)
						intersectionArr[tid][cur_index]++;
				}
			}

			string strBuf("");
			for(size_t j = i+1; j < numRef; j++){
				int common = intersectionArr[tid][j];
				int size0, size1;
				if(use64){
					size0 = sketches[i].hashList64.size();
					size1 = sketches[j].hashList64.size();
				}
				else{
					size0 = sketcharr.size();
					size1 = sketches[j].hashList.size();
				}
				if(!isContainment){
					int denom = size0 + size1 - common;
					double jaccard;
					if(size0 == 0 || size1 == 0)
						jaccard = 0.0;
					else
						jaccard = (double)common / denom;
					double mashD;
					if(jaccard == 1.0)
						mashD = 0.0;
					else if(jaccard == 0.0)
						mashD = 1.0;
					else
						mashD = (double)-1.0 / kmer_size * log((2 * jaccard)/(1.0 + jaccard));
					if(mashD < maxDist){
						strBuf += sketches[j].fileName + '\t' + file_name + '\t' + to_string(common) + '|' + to_string(size0) + '|' + to_string(size1) + '\t' + to_string(jaccard) + '\t' + to_string(mashD) + '\n';
					}
					//fprintf(fpArr[tid], " %s\t%s\t%d|%d|%d\t%lf\t%lf\n", sketches[j].fileName.c_str(), sketches[i].fileName.c_str(), common, size0, size1, jaccard, mashD);
				}
				else{
					int denom = std::min(size0, size1);
					double containment;
					if(size0 == 0 || size1 == 0)
						containment = 0.0;
					else
						containment = (double)common / denom;
					double AafD;
					if(containment == 1.0)
						AafD = 0.0;
					else if(containment == 0.0)
						AafD = 1.0;
					else
						AafD = (double)-1.0 / kmer_size * log(containment);
					if(AafD < maxDist)
						strBuf += sketches[j].fileName + '\t' + file_name + '\t' + to_string(common) + '|' + to_string(size0) + '|' + to_string(size1) + '\t' + to_string(containment) + '\t' + to_string(AafD) + '\n';
					//fprintf(fpArr[tid], " %s\t%s\t%d|%d|%d\t%lf\t%lf\n", sketches[j].fileName.c_str(), sketches[i].fileName.c_str(), common, size0, size1, containment, AafD);
				}
			}
			fprintf(fpArr[tid], "%s", strBuf.c_str());
			strBuf = "";
		}


		//cerr << "finished multithread computing" << endl;

		for(int i = 0; i < numThreads; i++)
		{
			fclose(fpArr[i]);
			fclose(fpIndexArr[i]);
			delete [] intersectionArr[i];
		}
		//cerr << "finished fpArr fclose" << endl;

#ifdef Timer
		double t2 = get_sec();
		cerr << "===================time of multiple threads distance computing and save the subFile is: " << t2 - t1 << endl;
#endif

		uint64_t totalSize = 0;
		uint64_t maxSize = 1LLU << 32; //max total distance file size 4GB
		bool isMerge = false;
		for(int i = 0; i < numThreads; i++){
			struct stat cur_stat;
			stat(dist_file_list[i].c_str(), &cur_stat);
			uint64_t curSize = cur_stat.st_size;
			totalSize += curSize;
		}
		if(totalSize <= maxSize)	isMerge = true;

		if(isMerge){
			FILE * cofp;
			FILE * com_cofp = fopen(outputFile.c_str(), "w");
			cerr << "-----save the output distance file: " << outputFile << endl;
			fprintf(com_cofp, " genome0\tgenome1\tcommon|size0|size1\tjaccard\tmashD\n");
			int bufSize = 1 << 24;
			int lengthRead = 0;
			char * bufRead = (char*)malloc((bufSize+1) * sizeof(char));
			for(int i = 0; i < numThreads; i++)
			{
				cofp = fopen(dist_file_list[i].c_str(), "rb+");
				while(1)
				{
					lengthRead = fread(bufRead, sizeof(char), bufSize, cofp);
					//cerr << "the lengthRead is: " << lengthRead << endl;
					fwrite(bufRead, sizeof(char), lengthRead, com_cofp);
					if(lengthRead < bufSize) break;
				}
				fclose(cofp);
				remove(dist_file_list[i].c_str());
				remove(dist_index_list[i].c_str());
			}
			remove(folderPath.c_str());

			free(bufRead);
			fclose(com_cofp);
		}
		else{
			cerr << "-----the output distance file is too big to merge into one single file, saving the result into directory: " << folderPath << endl;
			FILE * cofp1;
			string outputIndexFile = outputFile + ".index";
			cerr << "-----save the index between genomes and distance sub-files into: " << outputIndexFile << endl;
			FILE * com_cofp1 = fopen(outputIndexFile.c_str(), "w+");
			fprintf(com_cofp1, "genomeName\tdistFileName\n");
			int bufSize = 1 << 24;
			int lengthRead = 0;
			char * bufRead = (char*)malloc((bufSize+1) * sizeof(char));
			for(int i = 0; i < numThreads; i++){
				cofp1 = fopen(dist_index_list[i].c_str(), "rb+");
				while(1){
					lengthRead = fread(bufRead, sizeof(char), bufSize, cofp1);
					fwrite(bufRead, sizeof(char), lengthRead, com_cofp1);
					if(lengthRead < bufSize) break;
				}
				fclose(cofp1);
				remove(dist_index_list[i].c_str());
			}
			free(bufRead);
			fclose(com_cofp1);
		}

#ifdef Timer
		double t3 = get_sec();
		cerr << "===================time of merge the subFiles into final files is: " << t3 - t2 << endl;
#endif

	}

}
