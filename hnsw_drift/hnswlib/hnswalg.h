#pragma once


#include "visited_list_pool.h"
#include "hnswlib.h"
#include "dade.h"
#include <atomic>
#include <random>
#include <stdlib.h>
#include <assert.h>
#include <unordered_set>
#include <list>

using namespace std;

namespace hnswlib {
    typedef unsigned int tableint;
    typedef unsigned int linklistsizeint;

    template<typename dist_t>
    class HierarchicalNSW : public AlgorithmInterface<dist_t> {
    public:
        static const tableint max_update_element_locks = 65536;
        HierarchicalNSW(SpaceInterface<dist_t> *s) {
        }

        HierarchicalNSW(SpaceInterface<dist_t> *s, const std::string &location, bool nmslib = false, size_t max_elements=0) {
            loadIndex(location, s, max_elements);
        }

        HierarchicalNSW(SpaceInterface<dist_t> *s, size_t max_elements, size_t M = 16, size_t ef_construction = 200, size_t random_seed = 100) :
                link_list_locks_(max_elements), link_list_update_locks_(max_update_element_locks), element_levels_(max_elements) {
            max_elements_ = max_elements;

            num_deleted_ = 0;
            data_size_ = s->get_data_size();
            fstdistfunc_ = s->get_dist_func();
            dist_func_param_ = s->get_dist_func_param();
            M_ = M;
            maxM_ = M_;
            maxM0_ = M_ * 2;
            ef_construction_ = std::max(ef_construction,M_);
            ef_ = 10;

            level_generator_.seed(random_seed);
            update_probability_generator_.seed(random_seed + 1);

            size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
            size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(labeltype);
            offsetData_ = size_links_level0_;
            label_offset_ = size_links_level0_ + data_size_;
            offsetLevel0_ = 0;

            data_level0_memory_ = (char *) malloc(max_elements_ * size_data_per_element_);
            if (data_level0_memory_ == nullptr)
                throw std::runtime_error("Not enough memory");

            cur_element_count = 0;

            visited_list_pool_ = new VisitedListPool(1, max_elements);

            enterpoint_node_ = -1;
            maxlevel_ = -1;

            linkLists_ = (char **) malloc(sizeof(void *) * max_elements_);
            if (linkLists_ == nullptr)
                throw std::runtime_error("Not enough memory: HierarchicalNSW failed to allocate linklists");
            size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);
            mult_ = 1 / log(1.0 * M_);
            revSize_ = 1.0 / mult_;
        }

        struct CompareByFirst {
            constexpr bool operator()(std::pair<dist_t, tableint> const &a,
                                      std::pair<dist_t, tableint> const &b) const noexcept {
                return a.first < b.first;
            }
        };

        ~HierarchicalNSW() {

            free(data_level0_memory_);
            for (tableint i = 0; i < cur_element_count; i++) {
                if (element_levels_[i] > 0)
                    free(linkLists_[i]);
            }
            free(linkLists_);
            delete visited_list_pool_;
        }

        size_t max_elements_;
        size_t cur_element_count;
        size_t size_data_per_element_;
        size_t size_links_per_element_;
        size_t num_deleted_;

        size_t M_;
        size_t maxM_;
        size_t maxM0_;
        size_t ef_construction_;

        double mult_, revSize_;
        int maxlevel_;


        VisitedListPool *visited_list_pool_;
        std::mutex cur_element_count_guard_;

        std::vector<std::mutex> link_list_locks_;

        std::vector<std::mutex> link_list_update_locks_;
        tableint enterpoint_node_;

        size_t size_links_level0_;
        size_t offsetData_, offsetLevel0_;

        char *data_level0_memory_;
        char **linkLists_;
        std::vector<int> element_levels_;

        size_t data_size_;

        size_t label_offset_;
        DISTFUNC<dist_t> fstdistfunc_;
        void *dist_func_param_;
        std::unordered_map<labeltype, tableint> label_lookup_;

        std::default_random_engine level_generator_;
        std::default_random_engine update_probability_generator_;

        inline labeltype getExternalLabel(tableint internal_id) const {
            labeltype return_label;
            memcpy(&return_label,(data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), sizeof(labeltype));
            return return_label;
        }

        inline void setExternalLabel(tableint internal_id, labeltype label) const {
            memcpy((data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), &label, sizeof(labeltype));
        }

        inline labeltype *getExternalLabeLp(tableint internal_id) const {
            return (labeltype *) (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_);
        }

        inline char *getDataByInternalId(tableint internal_id) const {
            return (data_level0_memory_ + internal_id * size_data_per_element_ + offsetData_);
        }

        int getRandomLevel(double reverse_size) {
            std::uniform_real_distribution<double> distribution(0.0, 1.0);
            double r = -log(distribution(level_generator_)) * reverse_size;
            return (int) r;
        }


        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
        searchBaseLayer(tableint ep_id, const void *data_point, int layer) {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> candidateSet;


            dist_t lowerBound;
            if (!isMarkedDeleted(ep_id)) {
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
                top_candidates.emplace(dist, ep_id);
                lowerBound = dist;
                candidateSet.emplace(-dist, ep_id);
            } else {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidateSet.emplace(-lowerBound, ep_id);
            }
            visited_array[ep_id] = visited_array_tag;

            while (!candidateSet.empty()) {
                std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
                if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_construction_) {
                    break;
                }
                candidateSet.pop();

                tableint curNodeNum = curr_el_pair.second;

                std::unique_lock <std::mutex> lock(link_list_locks_[curNodeNum]);

                int *data;
                if (layer == 0) {
                    data = (int*)get_linklist0(curNodeNum);
                } else {
                    data = (int*)get_linklist(curNodeNum, layer);
                }
                size_t size = getListCount((linklistsizeint*)data);
                tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
#endif

                for (size_t j = 0; j < size; j++) {
                    tableint candidate_id = *(datal + j);
#ifdef USE_SSE
#endif
                    if (visited_array[candidate_id] == visited_array_tag) continue;
                    visited_array[candidate_id] = visited_array_tag;
                    char *currObj1 = (getDataByInternalId(candidate_id));

                    dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);
                    if (top_candidates.size() < ef_construction_ || lowerBound > dist1) {
                        candidateSet.emplace(-dist1, candidate_id);
#ifdef USE_SSE
#endif

                        if (!isMarkedDeleted(candidate_id))
                            top_candidates.emplace(dist1, candidate_id);

                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();

                        if (!top_candidates.empty())
                            lowerBound = top_candidates.top().first;
                    }
                }
            }
            visited_list_pool_->releaseVisitedList(vl);

            return top_candidates;
        }

        mutable std::atomic<long> metric_distance_computations;
        mutable std::atomic<long> metric_hops;

        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerST(tableint ep_id, const void *data_point, size_t ef) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            if (!has_deletions || !isMarkedDeleted(ep_id)) {
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
#ifdef COUNT_DIST_TIME
                dade::distance_time += stopw.getElapsedTimeMicro();
#endif          
                dade::tot_dist_calculation++;
                dade::tot_full_dist ++;
                lowerBound = dist;
                top_candidates.emplace(dist, ep_id);
                candidate_set.emplace(-dist, ep_id);
            } 
            else {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();

                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }

                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                        StopW stopw = StopW();
#endif
                        dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
#ifdef COUNT_DIST_TIME
                        dade::distance_time += stopw.getElapsedTimeMicro();
#endif                  
                        dade::tot_full_dist ++;
                        if (top_candidates.size() < ef || lowerBound > dist) {                      
                            candidate_set.emplace(-dist, candidate_id);
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                                top_candidates.emplace(dist, candidate_id);

                            if (top_candidates.size() > ef)
                                top_candidates.pop();

                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                    }
                }
            }
            dade::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerAD(tableint ep_id, const void *data_point, size_t ef) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t lowerBound;
            if (!has_deletions || !isMarkedDeleted(ep_id)) {
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
#ifdef COUNT_DIST_TIME
                dade::distance_time += stopw.getElapsedTimeMicro();
#endif          
                dade::tot_dist_calculation++;
                dade::tot_full_dist ++;
                lowerBound = dist;
                top_candidates.emplace(dist, ep_id);
                candidate_set.emplace(-dist, ep_id);
            } 
            else {
                lowerBound = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
                
                if ((-current_node_pair.first) > lowerBound && (top_candidates.size() == ef || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();

                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }

                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;

                        if (top_candidates.size() < ef){
                            char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                            StopW stopw = StopW();
#endif
                            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);    
#ifdef COUNT_DIST_TIME
                            dade::distance_time += stopw.getElapsedTimeMicro();
#endif                                         
                            dade::tot_full_dist ++;
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                                candidate_set.emplace(-dist, candidate_id);
                            if (!has_deletions || !isMarkedDeleted(candidate_id))
                                top_candidates.emplace(dist, candidate_id);
                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                        else {
#ifdef COUNT_DIST_TIME
                            StopW stopw = StopW();
#endif                            
                            dist_t dist = dade::dist_comp(lowerBound, getDataByInternalId(candidate_id), data_point, 0, 0);
#ifdef COUNT_DIST_TIME
                            dade::distance_time += stopw.getElapsedTimeMicro();
#endif                               
                            if(dist >= 0){
                                candidate_set.emplace(-dist, candidate_id);
                                if (!has_deletions || !isMarkedDeleted(candidate_id))
                                    top_candidates.emplace(dist, candidate_id);
                                if (top_candidates.size() > ef)
                                    top_candidates.pop();
                                if (!top_candidates.empty())
                                    lowerBound = top_candidates.top().first;
                            }
                        }
                    }
                }
            }
            dade::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        template <bool has_deletions, bool collect_metrics=false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerADstar(tableint ep_id, const void *data_point, size_t ef, size_t k) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> answers;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
            
            dist_t lowerBound;
            dist_t lowerBoundcan;
            if (!has_deletions || !isMarkedDeleted(ep_id)) {
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif                   
                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
#ifdef COUNT_DIST_TIME
                dade::distance_time += stopw.getElapsedTimeMicro();
#endif          
                dade::tot_dist_calculation++;          
                dade::tot_full_dist ++;
                lowerBound = dist;
                lowerBoundcan = dist;
                answers.emplace(dist, ep_id);
                top_candidates.emplace(dist, ep_id);
                candidate_set.emplace(-dist, ep_id);
            } 
            else {
                lowerBound = std::numeric_limits<dist_t>::max();
                lowerBoundcan = std::numeric_limits<dist_t>::max();
                candidate_set.emplace(-lowerBound, ep_id);
            }

            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> current_node_pair = candidate_set.top();

                if ((-current_node_pair.first) > top_candidates.top().first && (top_candidates.size() == ef || has_deletions == false)) {
                    break;
                }
                candidate_set.pop();

                tableint current_node_id = current_node_pair.second;
                int *data = (int *) get_linklist0(current_node_id);
                size_t size = getListCount((linklistsizeint*)data);
                if(collect_metrics){
                    metric_hops++;
                    metric_distance_computations+=size;
                }


                for (size_t j = 1; j <= size; j++) {
                    int candidate_id = *(data + j);
                    if (!(visited_array[candidate_id] == visited_array_tag)) {
                        cnt_visit ++;
                        visited_array[candidate_id] = visited_array_tag;


                        if (answers.size() < k){
                            char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                            StopW stopw = StopW();
#endif                            
                            dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);    
#ifdef COUNT_DIST_TIME
                            dade::distance_time += stopw.getElapsedTimeMicro();
#endif                             
                            dade::tot_full_dist ++;
                            if (!has_deletions || !isMarkedDeleted(candidate_id)){
                                candidate_set.emplace(-dist, candidate_id);
                                top_candidates.emplace(dist, candidate_id);
                                answers.emplace(dist, candidate_id);
                            }
                            if (!answers.empty())
                                lowerBound = answers.top().first;
                            if (!top_candidates.empty())
                                lowerBoundcan = top_candidates.top().first;
                        }
                        else {
                            char *currObj1 = (getDataByInternalId(candidate_id));
#ifdef COUNT_DIST_TIME
                            StopW stopw = StopW();
#endif                            
                            dist_t dist = dade::dist_comp(lowerBound, currObj1, data_point, 0, 0);
#ifdef COUNT_DIST_TIME
                            dade::distance_time += stopw.getElapsedTimeMicro();
#endif                              
                            if(dist >= 0){
                                candidate_set.emplace(-dist, candidate_id);
                                if(!has_deletions || !isMarkedDeleted(candidate_id)){
                                    top_candidates.emplace(dist, candidate_id);
                                    answers.emplace(dist, candidate_id);
                                }
                                if(top_candidates.size() > ef)
                                    top_candidates.pop();
                                if(answers.size() > k)
                                    answers.pop();

                                if (!answers.empty())
                                    lowerBound = answers.top().first;
                                if (!top_candidates.empty())
                                    lowerBoundcan = top_candidates.top().first;
                            }
                            else{
                                if(top_candidates.size() < ef || lowerBoundcan > -dist){
                                    top_candidates.emplace(-dist, candidate_id);
                                    candidate_set.emplace(dist, candidate_id);
                                }
                                if(top_candidates.size() > ef){
                                    top_candidates.pop();
                                }
                                if (!top_candidates.empty())
                                    lowerBoundcan = top_candidates.top().first;
                            }
                        }
                    }
                }
            }
            dade::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return answers;
        }
        void getNeighborsByHeuristic2(
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M) {
            if (top_candidates.size() < M) {
                return;
            }

            std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
            std::vector<std::pair<dist_t, tableint>> return_list;
            while (top_candidates.size() > 0) {
                queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
                top_candidates.pop();
            }

            while (queue_closest.size()) {
                if (return_list.size() >= M)
                    break;
                std::pair<dist_t, tableint> curent_pair = queue_closest.top();
                dist_t dist_to_query = -curent_pair.first;
                queue_closest.pop();
                bool good = true;

                for (std::pair<dist_t, tableint> second_pair : return_list) {
                    dist_t curdist =
                            fstdistfunc_(getDataByInternalId(second_pair.second),
                                         getDataByInternalId(curent_pair.second),
                                         dist_func_param_);;
                    if (curdist < dist_to_query) {
                        good = false;
                        break;
                    }
                }
                if (good) {
                    return_list.push_back(curent_pair);
                }
            }

            for (std::pair<dist_t, tableint> curent_pair : return_list) {
                top_candidates.emplace(-curent_pair.first, curent_pair.second);
            }
        }


        linklistsizeint *get_linklist0(tableint internal_id) const {
            return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
        };

        linklistsizeint *get_linklist0(tableint internal_id, char *data_level0_memory_) const {
            return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
        };

        linklistsizeint *get_linklist(tableint internal_id, int level) const {
            return (linklistsizeint *) (linkLists_[internal_id] + (level - 1) * size_links_per_element_);
        };

        linklistsizeint *get_linklist_at_level(tableint internal_id, int level) const {
            return level == 0 ? get_linklist0(internal_id) : get_linklist(internal_id, level);
        };

        tableint mutuallyConnectNewElement(const void *data_point, tableint cur_c,
                                       std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level, bool isUpdate) {
            size_t Mcurmax = level ? maxM_ : maxM0_;
            getNeighborsByHeuristic2(top_candidates, M_);
            if (top_candidates.size() > M_)
                throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

            std::vector<tableint> selectedNeighbors;
            selectedNeighbors.reserve(M_);
            while (top_candidates.size() > 0) {
                selectedNeighbors.push_back(top_candidates.top().second);
                top_candidates.pop();
            }

            tableint next_closest_entry_point = selectedNeighbors.back();

            {
                linklistsizeint *ll_cur;
                if (level == 0)
                    ll_cur = get_linklist0(cur_c);
                else
                    ll_cur = get_linklist(cur_c, level);

                if (*ll_cur && !isUpdate) {
                    throw std::runtime_error("The newly inserted element should have blank link list");
                }
                setListCount(ll_cur,selectedNeighbors.size());
                tableint *data = (tableint *) (ll_cur + 1);
                for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                    if (data[idx] && !isUpdate)
                        throw std::runtime_error("Possible memory corruption");
                    if (level > element_levels_[selectedNeighbors[idx]])
                        throw std::runtime_error("Trying to make a link on a non-existent level");

                    data[idx] = selectedNeighbors[idx];

                }
            }

            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {

                std::unique_lock <std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

                linklistsizeint *ll_other;
                if (level == 0)
                    ll_other = get_linklist0(selectedNeighbors[idx]);
                else
                    ll_other = get_linklist(selectedNeighbors[idx], level);

                size_t sz_link_list_other = getListCount(ll_other);

                if (sz_link_list_other > Mcurmax)
                    throw std::runtime_error("Bad value of sz_link_list_other");
                if (selectedNeighbors[idx] == cur_c)
                    throw std::runtime_error("Trying to connect an element to itself");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                tableint *data = (tableint *) (ll_other + 1);

                bool is_cur_c_present = false;
                if (isUpdate) {
                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        if (data[j] == cur_c) {
                            is_cur_c_present = true;
                            break;
                        }
                    }
                }

                if (!is_cur_c_present) {
                    if (sz_link_list_other < Mcurmax) {
                        data[sz_link_list_other] = cur_c;
                        setListCount(ll_other, sz_link_list_other + 1);
                    } else {
                        dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                    dist_func_param_);
                        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                        candidates.emplace(d_max, cur_c);

                        for (size_t j = 0; j < sz_link_list_other; j++) {
                            candidates.emplace(
                                    fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                                 dist_func_param_), data[j]);
                        }

                        getNeighborsByHeuristic2(candidates, Mcurmax);

                        int indx = 0;
                        while (candidates.size() > 0) {
                            data[indx] = candidates.top().second;
                            candidates.pop();
                            indx++;
                        }

                        setListCount(ll_other, indx);
                    }
                }
            }

            return next_closest_entry_point;
        }

        template <bool has_deletions, bool collect_metrics = false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerRTIVA(tableint ep_id, const void *data_point, size_t ef) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            const size_t D = *((size_t*)dist_func_param_);
            const size_t P  = rtiva_pca_dims_;
            const size_t NW = rtiva_n_words_;
            const float* q  = (const float*)data_point;

            std::vector<float> projq(P, 0.0f);
            for (size_t i = 0; i < P; i++) {
                const float* row = rtiva_P_ + i * D;
                float v = 0;
                for (size_t j = 0; j < D; j++) v += row[j] * (q[j] - rtiva_mean_[j]);
                projq[i] = v;
            }
            float norm2_q = 0, l1_q = 0;
            for (size_t i = 0; i < P; i++) { norm2_q += projq[i]*projq[i]; l1_q += std::fabs(projq[i]); }
            float norm_q  = std::sqrt(norm2_q);
            float sqrt_p  = std::sqrt((float)P);
            float x0_q    = (norm_q > 1e-12f) ? l1_q / (sqrt_p * norm_q) : 0.0f;
            std::vector<uint64_t> qbits(NW, 0);
            for (size_t i = 0; i < P; i++)
                if (projq[i] >= 0.0f) qbits[i >> 6] |= (uint64_t(1) << (i & 63));

            const float sigma   = rtiva_sigma_;
            const float delta_g = sigma * (float)M_PI / (2.0f * std::sqrt(std::max(rtiva_peff_, 1.0f)));

            dist_t lowerBound;
            {
                dist_t d0 = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
                dade::tot_full_dist++;
                lowerBound = d0;
                top_candidates.emplace(d0, ep_id);
                candidate_set.emplace(-d0, ep_id);
            }
            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> cur = candidate_set.top();
                if ((-cur.first) > lowerBound && top_candidates.size() == ef) break;
                candidate_set.pop();

                tableint curNode = cur.second;
                int *data = (int*) get_linklist0(curNode);
                size_t size = getListCount((linklistsizeint*)data);
                if (collect_metrics) { metric_hops++; metric_distance_computations += size; }

                for (size_t j = 1; j <= size; j++) {
                    int cand = *(data + j);
                    if (visited_array[cand] == visited_array_tag) continue;
                    cnt_visit++;
                    visited_array[cand] = visited_array_tag;

                    if (top_candidates.size() < ef) {
                        dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                        dade::tot_full_dist++;
                        candidate_set.emplace(-d, cand);
                        top_candidates.emplace(d, cand);
                        if (top_candidates.size() > ef) top_candidates.pop();
                        lowerBound = top_candidates.top().first;
                    } else {
                        rtiva_tot_cand_++;
                        const uint64_t* xb = rtiva_hcode_ + (size_t)cand * NW;
                        int H = 0;
                        for (size_t w = 0; w < NW; w++)
                            H += __builtin_popcountll(qbits[w] ^ xb[w]);
                        float nx     = rtiva_norm_[cand];
                        float x0_use = std::min(x0_q, rtiva_x0_[cand]);
                        float peff_x = (float)P * ((float)M_PI / 2.0f) * x0_use * x0_use;
                        float delta  = (peff_x > rtiva_peff_)
                                       ? sigma * (float)M_PI / (2.0f * std::sqrt(peff_x))
                                       : delta_g;
                        float angle  = (float)M_PI * (float)H / (float)P - delta;
                        float cos_ub = (angle <= 0.0f) ? 1.0f : std::cos(angle);
                        float d2_lb  = norm2_q + nx*nx - 2.0f*norm_q*nx*cos_ub;
                        if (d2_lb > lowerBound) {
                            rtiva_tot_pruned_++;
                            continue;
                        }
                        dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                        dade::tot_full_dist++;
                        if (lowerBound > d) {
                            candidate_set.emplace(-d, cand);
                            top_candidates.emplace(d, cand);
                            if (top_candidates.size() > ef) top_candidates.pop();
                            lowerBound = top_candidates.top().first;
                        }
                    }
                }
            }
            dade::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }


        bool            drift_enabled_ = false;
        bool            drift_use_ee_  = false;
        size_t          drift_P_ = 0, drift_NW_ = 0, drift_C_ = 0, drift_stride_ = 0;
        float           drift_delta_ = 0.3f;
        const char*     drift_slots_ = nullptr;
        const float*    drift_R_     = nullptr;
        const float*    drift_cent_  = nullptr;
        const float*    drift_Rc_    = nullptr;
        mutable std::vector<float>    drift_Rq_, drift_cnorm_, drift_cnorm2_, drift_coslut_;
        mutable std::vector<uint64_t> drift_ccode_;
        mutable std::vector<uint32_t> drift_tag_;
        mutable uint32_t drift_gen_ = 0;
        const float* drift_qproj_ = nullptr;
        void setDriftQueryProjection(const float* gq) { drift_qproj_ = gq; }
        mutable unsigned long long drift_cand_ = 0, drift_pruned_ = 0, drift_clusters_ = 0;

        bool   inline_gate_ = false;
        size_t inline_off_ = 0, inline_slot_ = 0;
        bool   drift_twopass_ = false;
        mutable float drift_touch_sink_ = 0.f;
        void setDriftTwoPass(bool b) { drift_twopass_ = b; }
        bool drift_upper_ee_ = false; bool drift_diag_ = false;
        static constexpr int DIAG_NB = 8000; static constexpr float DIAG_LO = -40.f, DIAG_W = 0.01f;
        mutable std::vector<unsigned long long> diag_hist_acc_ = std::vector<unsigned long long>(DIAG_NB + 2, 0ull);
        mutable unsigned long long diag_gated_ = 0, diag_acc_ = 0, diag_fp_ = 0;
        void driftDiagReset() const { std::fill(diag_hist_acc_.begin(), diag_hist_acc_.end(), 0ull); diag_gated_ = diag_acc_ = diag_fp_ = 0; }
        float driftDiagQuantile(double q) const {
            if (!diag_acc_) return NAN; unsigned long long need = (unsigned long long)std::ceil(q * diag_acc_), s = 0;
            for (int i = 0; i < DIAG_NB + 2; i++) { s += diag_hist_acc_[i]; if (s >= need) return i == 0 ? DIAG_LO : (i == DIAG_NB + 1 ? 1e9f : DIAG_LO + (i - 0.5f) * DIAG_W); }
            return 1e9f; }
        float driftDiagMax() const { for (int i = DIAG_NB + 1; i >= 0; i--) if (diag_hist_acc_[i]) return i == DIAG_NB + 1 ? 1e9f : DIAG_LO + i * DIAG_W; return NAN; }
        bool   drift_plus_ = false;  mutable size_t drift_K_ = 100;
        mutable std::vector<float> drift_coslut0_;
        void setDriftPlus(bool b, size_t K) { drift_plus_ = b; drift_K_ = K; }
        mutable std::vector<uint32_t> drift_exact_tag_;
        mutable unsigned long long drift_pop_exact_ = 0;
        void inlineDriftSlots(const char* slots, size_t stride, size_t slot_bytes) {
            const size_t old_size = size_data_per_element_;
            const size_t new_size = old_size + maxM0_ * slot_bytes;
            char* mem = (char*) malloc(max_elements_ * new_size);
            if (!mem) throw std::runtime_error("inlineDriftSlots: malloc failed");
            #pragma omp parallel for schedule(static)
            for (long long i = 0; i < (long long) cur_element_count; i++) {
                const char* src = data_level0_memory_ + (size_t) i * old_size;
                char* dst = mem + (size_t) i * new_size;
                memcpy(dst, src, old_size);
                memset(dst + old_size, 0, maxM0_ * slot_bytes);
                linklistsizeint* ll = (linklistsizeint*) (src + offsetLevel0_);
                size_t cnt = getListCount(ll);
                const tableint* ids = (const tableint*) (ll + 1);
                for (size_t j = 0; j < cnt && j < maxM0_; j++)
                    memcpy(dst + old_size + j * slot_bytes, slots + (size_t) ids[j] * stride, slot_bytes);
            }
            free(data_level0_memory_);
            data_level0_memory_ = mem;
            inline_off_ = old_size; inline_slot_ = slot_bytes; size_data_per_element_ = new_size;
            inline_gate_ = true;
        }

        size_t recslot_off_ = 0; bool recslot_ = false;
        void recordDriftSlots(const char* slots, size_t stride) {
            const size_t old_size = size_data_per_element_;
            const size_t new_size = old_size + stride;
            char* mem = (char*) realloc(data_level0_memory_, max_elements_ * new_size);
            if (!mem) throw std::runtime_error("recordDriftSlots: realloc failed");
            data_level0_memory_ = mem;
            for (long long i = (long long) cur_element_count - 1; i >= 0; i--) {
                memmove(mem + (size_t) i * new_size, mem + (size_t) i * old_size, old_size);
                memcpy(mem + (size_t) i * new_size + old_size, slots + (size_t) i * stride, stride);
            }
            size_data_per_element_ = new_size; recslot_off_ = old_size; recslot_ = true;
        }

        bool slotfront_ = false;
        void recordDriftSlotsFront(const char* slots, size_t stride) {
            const size_t old_size = size_data_per_element_, old_off = offsetData_;
            const size_t tail = old_size - old_off;
            const size_t new_off = (old_off + stride + 63) / 64 * 64;
            const size_t new_size = (new_off + tail + 63) / 64 * 64;
            char* mem = (char*) aligned_alloc(64, max_elements_ * new_size);
            if (!mem) throw std::runtime_error("recordDriftSlotsFront: aligned_alloc failed");
            #pragma omp parallel for schedule(static)
            for (long long i = 0; i < (long long) cur_element_count; i++) {
                const char* src = data_level0_memory_ + (size_t) i * old_size;
                char* dst = mem + (size_t) i * new_size;
                memset(dst, 0, new_size);
                memcpy(dst, src, old_off);
                memcpy(dst + new_off - stride, slots + (size_t) i * stride, stride);
                memcpy(dst + new_off, src + old_off, tail);
            }
            free(data_level0_memory_); data_level0_memory_ = mem;
            label_offset_ += new_off - old_off; offsetData_ = new_off; size_data_per_element_ = new_size;
            recslot_off_ = new_off - stride; recslot_ = true; slotfront_ = true;
        }

        void setDriftDelta(float delta) {
            drift_delta_ = delta;
            drift_coslut_.resize(drift_P_ + 1); drift_coslut0_.resize(drift_P_ + 1);
            for (size_t h = 0; h <= drift_P_; h++) {
                float ang = (float)M_PI * (float)h / (float)drift_P_ - delta;
                drift_coslut_[h] = (ang <= 0.f) ? 1.f : std::cos(ang);
                drift_coslut0_[h] = std::cos((float)M_PI * (float)h / (float)drift_P_);
            }
        }

        void setDRIFT(size_t P, size_t C, const char* slots, size_t stride,
                      const float* R, const float* cent, const float* Rc,
                      float delta, bool use_ee) {
            drift_P_ = P; drift_NW_ = (P + 63) / 64; drift_C_ = C;
            drift_slots_ = slots; drift_stride_ = stride;
            drift_R_ = R; drift_cent_ = cent; drift_Rc_ = Rc;
            drift_use_ee_ = use_ee; drift_enabled_ = true;
            drift_Rq_.assign(P, 0.f); drift_cnorm_.assign(C, 0.f); drift_cnorm2_.assign(C, 0.f);
            drift_ccode_.assign(C * drift_NW_, 0ull); drift_tag_.assign(C, 0u);
            drift_gen_ = 0; setDriftDelta(delta);
        }


        bool   vp_enabled_ = false;
        size_t vp_off_gv_ = 0, vp_off_slots_ = 0, vp_slot_ = 32;
        std::vector<float> vp_G_;
        void buildVertexPivotSlots(const float* G, size_t P, float delta, bool use_ee) {
            drift_P_ = P; drift_NW_ = (P + 63) / 64; drift_use_ee_ = use_ee;
            if (drift_NW_ > 8) throw std::runtime_error("vertex-pivot: P > 512 unsupported (query code lives in uint64_t[8])");
            const size_t Dd0 = *((size_t*)dist_func_param_);
            vp_G_.assign(G, G + P * Dd0); drift_R_ = vp_G_.data();
            drift_Rq_.assign(P, 0.f); setDriftDelta(delta);
            const size_t Dd = *((size_t*)dist_func_param_);
            const size_t slot = ((16 + 8 * drift_NW_) + 31) / 32 * 32;
            const size_t old_size = size_data_per_element_;
            const size_t off_gv = old_size, off_slots = old_size + P * sizeof(float);
            const size_t new_size = off_slots + maxM0_ * slot;
            char* mem = (char*) malloc(max_elements_ * new_size);
            if (!mem) throw std::runtime_error("buildVertexPivotSlots: malloc failed");
            #pragma omp parallel for schedule(static)
            for (long long i = 0; i < (long long) cur_element_count; i++) {
                const char* src = data_level0_memory_ + (size_t) i * old_size;
                char* dst = mem + (size_t) i * new_size;
                memcpy(dst, src, old_size); memset(dst + old_size, 0, new_size - old_size);
                const float* v = (const float*)(src + offsetData_);
                float* gv = (float*)(dst + off_gv);
                for (size_t p = 0; p < P; p++) { const float* g = G + p * Dd; float s = 0.f; for (size_t j = 0; j < Dd; j++) s += g[j] * v[j]; gv[p] = s; }
            }
            #pragma omp parallel for schedule(static)
            for (long long i = 0; i < (long long) cur_element_count; i++) {
                char* rec = mem + (size_t) i * new_size;
                const float* v = (const float*)(rec + offsetData_);
                const float* gv = (const float*)(rec + off_gv);
                linklistsizeint* ll = (linklistsizeint*)(rec + offsetLevel0_);
                size_t cnt = getListCount(ll); const tableint* ids = (const tableint*)(ll + 1);
                for (size_t j = 0; j < cnt && j < maxM0_; j++) {
                    const char* orec = mem + (size_t) ids[j] * new_size;
                    const float* o = (const float*)(orec + offsetData_); const float* go = (const float*)(orec + off_gv);
                    float b2 = 0.f; for (size_t d = 0; d < Dd; d++) { float t = o[d] - v[d]; b2 += t * t; }
                    char* s = rec + off_slots + j * slot;
                    *(float*)(s) = std::sqrt(b2); *(float*)(s + 4) = b2; *(uint32_t*)(s + 8) = 0xFFFFFFFFu;
                    uint64_t* code = (uint64_t*)(s + 16); for (size_t w = 0; w < drift_NW_; w++) code[w] = 0;
                    for (size_t p = 0; p < P; p++) if (go[p] - gv[p] >= 0.f) code[p >> 6] |= (uint64_t(1) << (p & 63));
                }
            }
            free(data_level0_memory_); data_level0_memory_ = mem;
            size_data_per_element_ = new_size; vp_off_gv_ = off_gv; vp_off_slots_ = off_slots; vp_slot_ = slot;
            vp_enabled_ = true; drift_enabled_ = true;
        }

        template <bool has_deletions, bool collect_metrics = false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerVP(tableint ep_id, const void *data_point, size_t ef) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
            if (!vp_enabled_) throw std::runtime_error("adaptive==12 without buildVertexPivotSlots");
            const float* q  = (const float*)data_point;
            const size_t Dd = *((size_t*)dist_func_param_);
            const size_t P  = drift_P_, NW = drift_NW_;
            drift_gen_++;
            if (drift_qproj_) { for (size_t p = 0; p < P; p++) drift_Rq_[p] = drift_qproj_[p]; }
            else { for (size_t p = 0; p < P; p++) { const float* r = drift_R_ + p * Dd; float s = 0.f; for (size_t j = 0; j < Dd; j++) s += r[j] * q[j]; drift_Rq_[p] = s; } }

            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            dade::tot_full_dist++;
            dist_t lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;
            uint64_t qc[8];
            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> cur = candidate_set.top();
                if ((-cur.first) > lowerBound && top_candidates.size() == ef) break;
                candidate_set.pop();
                const char* rec = getDataByInternalId(cur.second) - offsetData_;
                int *data = (int *) (rec + offsetLevel0_);
                size_t size = getListCount((linklistsizeint*)data);
                if (collect_metrics) { metric_hops++; metric_distance_computations += size; }
                tableint surv[256]; int nsurv = 0;
                const bool full0 = (top_candidates.size() >= ef);
                const float lb0 = full0 ? (float)lowerBound : INFINITY;
                const float a2 = (float)(-cur.first), a = std::sqrt(a2 > 0.f ? a2 : 0.f);
                bool formed = false;
                for (size_t j = 1; j <= size; j++) {
                    int cand = *(data + j);
                    if (visited_array[cand] == visited_array_tag) continue;
                    cnt_visit++;
                    visited_array[cand] = visited_array_tag;
                    if (full0) {
                        if (!formed) {
                            const float* gv = (const float*)(rec + vp_off_gv_);
                            for (size_t w = 0; w < NW; w++) qc[w] = 0;
                            for (size_t p = 0; p < P; p++) if (drift_Rq_[p] - gv[p] >= 0.f) qc[p >> 6] |= (uint64_t(1) << (p & 63));
                            formed = true; drift_clusters_++;
                        }
                        const char* slot = rec + vp_off_slots_ + (j - 1) * vp_slot_;
                        const uint64_t* xc = (const uint64_t*)(slot + 16);
                        int H = 0; for (size_t w = 0; w < NW; w++) H += __builtin_popcountll(qc[w] ^ xc[w]);
                        const float b = *(const float*)slot, b2 = *(const float*)(slot + 4);
                        float lb = a2 + b2 - 2.f * a * b * drift_coslut_[H];
                        drift_cand_++;
                        if (lb > lb0) { drift_pruned_++; continue; }
                    }
                    surv[nsurv++] = (tableint)cand;
                }
                float sink = 0.f;
                for (int t = 0; t < nsurv; t++) sink += *(const float*)getDataByInternalId(surv[t]);
                drift_touch_sink_ += sink;
                for (int t = 0; t < nsurv; t++) {
                    tableint cand = surv[t]; dist_t d;
                    if (top_candidates.size() < ef) {
                        d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_); dade::tot_full_dist++;
                        candidate_set.emplace(-d, cand); top_candidates.emplace(d, cand);
                        if (top_candidates.size() > ef) top_candidates.pop();
                        lowerBound = top_candidates.top().first; continue;
                    }
                    if (drift_use_ee_) { d = dade::dist_comp(lowerBound, getDataByInternalId(cand), data_point, 0, 0); if (d < 0) continue; }
                    else { d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_); dade::tot_full_dist++; }
                    if (lowerBound > d) {
                        candidate_set.emplace(-d, cand); top_candidates.emplace(d, cand);
                        if (top_candidates.size() > ef) top_candidates.pop();
                        lowerBound = top_candidates.top().first;
                    }
                }
            }
            dade::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return top_candidates;
        }

        template <bool has_deletions, bool collect_metrics = false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerDRIFT(tableint ep_id, const void *data_point, size_t ef) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            const float* q  = (const float*)data_point;
            const size_t Dd = *((size_t*)dist_func_param_);
            const size_t P  = drift_P_, NW = drift_NW_;

            drift_gen_++;
            if (drift_qproj_) {
                for (size_t p = 0; p < P; p++) drift_Rq_[p] = drift_qproj_[p];
            } else {
                for (size_t p = 0; p < P; p++) {
                    const float* r = drift_R_ + p * Dd; float s = 0.f;
                    for (size_t j = 0; j < Dd; j++) s += r[j] * q[j];
                    drift_Rq_[p] = s;
                }
            }

            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            dade::tot_full_dist++;
            dist_t lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> answers;
            if (drift_plus_) {
                answers.emplace(dist, ep_id);
                if (drift_exact_tag_.size() != max_elements_) drift_exact_tag_.assign(max_elements_, 0u);
                drift_exact_tag_[ep_id] = drift_gen_;
            }
            auto ensure_cluster = [&](uint32_t c) {
                if (drift_tag_[c] == drift_gen_) return;
                drift_tag_[c] = drift_gen_;
                const float* cc = drift_cent_ + (size_t)c * Dd; float s2 = 0.f;
                for (size_t jj = 0; jj < Dd; jj++) { float t = q[jj] - cc[jj]; s2 += t * t; }
                drift_cnorm2_[c] = s2; drift_cnorm_[c] = std::sqrt(s2);
                const float* rc = drift_Rc_ + (size_t)c * P;
                uint64_t* code = drift_ccode_.data() + (size_t)c * NW;
                for (size_t w = 0; w < NW; w++) code[w] = 0;
                for (size_t p = 0; p < P; p++)
                    if (drift_Rq_[p] - rc[p] >= 0.f) code[p >> 6] |= (uint64_t(1) << (p & 63));
                drift_clusters_++;
            };

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> cur = candidate_set.top();
                if ((-cur.first) > lowerBound && top_candidates.size() == ef) break;
                candidate_set.pop();
                int *data = (int *) get_linklist0(cur.second);
                size_t size = getListCount((linklistsizeint*)data);
                if (collect_metrics) { metric_hops++; metric_distance_computations += size; }

                if (drift_plus_) {
                    if (drift_exact_tag_[cur.second] != drift_gen_) {
                        drift_exact_tag_[cur.second] = drift_gen_; drift_pop_exact_++;
                        const char* rec = getDataByInternalId(cur.second); dist_t d;
                        if (answers.size() < drift_K_) { d = fstdistfunc_(data_point, rec, dist_func_param_); dade::tot_full_dist++; answers.emplace(d, cur.second); }
                        else {
                            const float thr = (float)answers.top().first;
                            if (drift_use_ee_) d = dade::dist_comp(thr, rec, data_point, 0, 0);
                            else { d = fstdistfunc_(data_point, rec, dist_func_param_); dade::tot_full_dist++; if (d >= thr) d = -d; }
                            if (d >= 0) { answers.emplace(d, cur.second); if (answers.size() > drift_K_) answers.pop(); }
                        }
                    }
                    tableint surv[256]; int nsurv = 0;
                    const bool fullK = (answers.size() >= drift_K_);
                    const float thrK = fullK ? (float)answers.top().first : INFINITY;
                    auto push_est = [&](float est, tableint cand) {
                        if (top_candidates.size() < ef || lowerBound > est) {
                            top_candidates.emplace(est, cand); candidate_set.emplace(-est, cand);
                            if (top_candidates.size() > ef) top_candidates.pop();
                            lowerBound = top_candidates.top().first;
                        }
                    };
                    for (size_t j = 1; j <= size; j++) {
                        int cand = *(data + j);
                        if (visited_array[cand] == visited_array_tag) continue;
                        cnt_visit++;
                        visited_array[cand] = visited_array_tag;
                        if (!fullK) { surv[nsurv++] = (tableint)cand; continue; }
                        const char* slot = inline_gate_
                            ? ((const char*) data - offsetLevel0_ + inline_off_ + (j - 1) * inline_slot_)
                            : (drift_slots_ + (size_t)cand * drift_stride_);
                        uint32_t c = *(const uint32_t*)(slot + 8);
                        ensure_cluster(c);
                        const uint64_t* qc = drift_ccode_.data() + (size_t)c * NW;
                        const uint64_t* xc = (const uint64_t*)(slot + 16);
                        int H = 0; for (size_t w = 0; w < NW; w++) H += __builtin_popcountll(qc[w] ^ xc[w]);
                        const float a = drift_cnorm_[c], a2 = drift_cnorm2_[c];
                        const float b = *(const float*)slot, b2 = *(const float*)(slot + 4);
                        const float lb = a2 + b2 - 2.f * a * b * drift_coslut_[H];
                        drift_cand_++;
                        if (drift_diag_) {
                            const float dt = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                            diag_gated_++;
                            if (dt < thrK) {
                                diag_acc_++;
                                float cs = (a > 0.f && b > 0.f) ? (a2 + b2 - dt) / (2.f * a * b) : 1.f; cs = std::max(-1.f, std::min(1.f, cs));
                                const float z = ((float)M_PI * (float)H / (float)P - std::acos(cs)) * (2.f * std::sqrt((float)P) / (float)M_PI);
                                int bi = (int)std::floor((z - DIAG_LO) / DIAG_W) + 1; bi = std::max(0, std::min(DIAG_NB + 1, bi));
                                diag_hist_acc_[bi]++;
                                if (lb > thrK) diag_fp_++;
                            }
                            surv[nsurv++] = (tableint)cand; continue;
                        }
                        if (lb > thrK) { drift_pruned_++; push_est(a2 + b2 - 2.f * a * b * drift_coslut0_[H], (tableint)cand); continue; }
                        surv[nsurv++] = (tableint)cand;
                    }
                    float sink = 0.f;
                    for (int t = 0; t < nsurv; t++) sink += *(const float*)getDataByInternalId(surv[t]);
                    drift_touch_sink_ += sink;
                    for (int t = 0; t < nsurv; t++) {
                        tableint cand = surv[t]; dist_t d;
                        if (answers.size() < drift_K_) {
                            d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_); dade::tot_full_dist++;
                            candidate_set.emplace(-d, cand); top_candidates.emplace(d, cand); answers.emplace(d, cand);
                            drift_exact_tag_[cand] = drift_gen_;
                            if (top_candidates.size() > ef) top_candidates.pop();
                            lowerBound = top_candidates.top().first; continue;
                        }
                        const float thr = (float)answers.top().first;
                        if (drift_use_ee_) d = dade::dist_comp(thr, getDataByInternalId(cand), data_point, 0, 0);
                        else { d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_); dade::tot_full_dist++; if (d >= thr) d = -d; }
                        if (d >= 0) {
                            candidate_set.emplace(-d, cand); top_candidates.emplace(d, cand); answers.emplace(d, cand);
                            drift_exact_tag_[cand] = drift_gen_;
                            if (top_candidates.size() > ef) top_candidates.pop();
                            if (answers.size() > drift_K_) answers.pop();
                            lowerBound = top_candidates.top().first;
                        } else push_est(-d, cand);
                    }
                    continue;
                }
                if (drift_twopass_) {
                    tableint surv[256]; int nsurv = 0;
                    const bool full0 = (top_candidates.size() >= ef);
                    const float lb0 = full0 ? (float)lowerBound : INFINITY;
                    for (size_t j = 1; j <= size; j++) {
                        int cand = *(data + j);
                        if (visited_array[cand] == visited_array_tag) continue;
                        cnt_visit++;
                        visited_array[cand] = visited_array_tag;
                        if (full0) {
                            const char* slot = inline_gate_
                                ? ((const char*) data - offsetLevel0_ + inline_off_ + (j - 1) * inline_slot_)
                                : (drift_slots_ + (size_t)cand * drift_stride_);
                            uint32_t c = *(const uint32_t*)(slot + 8);
                            if (drift_tag_[c] != drift_gen_) {
                                drift_tag_[c] = drift_gen_;
                                const float* cc = drift_cent_ + (size_t)c * Dd; float s2 = 0.f;
                                for (size_t jj = 0; jj < Dd; jj++) { float t = q[jj] - cc[jj]; s2 += t * t; }
                                drift_cnorm2_[c] = s2; drift_cnorm_[c] = std::sqrt(s2);
                                const float* rc = drift_Rc_ + (size_t)c * P;
                                uint64_t* code = drift_ccode_.data() + (size_t)c * NW;
                                for (size_t w = 0; w < NW; w++) code[w] = 0;
                                for (size_t p = 0; p < P; p++)
                                    if (drift_Rq_[p] - rc[p] >= 0.f) code[p >> 6] |= (uint64_t(1) << (p & 63));
                                drift_clusters_++;
                            }
                            const uint64_t* qc = drift_ccode_.data() + (size_t)c * NW;
                            const uint64_t* xc = (const uint64_t*)(slot + 16);
                            int H = 0; for (size_t w = 0; w < NW; w++) H += __builtin_popcountll(qc[w] ^ xc[w]);
                            const float a = drift_cnorm_[c], a2 = drift_cnorm2_[c];
                            const float b = *(const float*)slot, b2 = *(const float*)(slot + 4);
                            float lb = a2 + b2 - 2.f * a * b * drift_coslut_[H];
                            drift_cand_++;
                            if (drift_diag_) {
                                const float dt = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                                diag_gated_++;
                                if (dt < lb0) {
                                    diag_acc_++;
                                    float cs = (a > 0.f && b > 0.f) ? (a2 + b2 - dt) / (2.f * a * b) : 1.f; cs = std::max(-1.f, std::min(1.f, cs));
                                    const float z = ((float)M_PI * (float)H / (float)P - std::acos(cs)) * (2.f * std::sqrt((float)P) / (float)M_PI);
                                    int bi = (int)std::floor((z - DIAG_LO) / DIAG_W) + 1; bi = std::max(0, std::min(DIAG_NB + 1, bi));
                                    diag_hist_acc_[bi]++;
                                    if (lb > lb0) diag_fp_++;
                                }
                            } else if (lb > lb0) { drift_pruned_++; continue; }
                        }
                        surv[nsurv++] = (tableint)cand;
                    }
                    float sink = 0.f;
                    for (int t = 0; t < nsurv; t++) sink += *(const float*)getDataByInternalId(surv[t]);
                    drift_touch_sink_ += sink;
                    for (int t = 0; t < nsurv; t++) {
                        tableint cand = surv[t]; dist_t d;
                        if (top_candidates.size() < ef) {
                            d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_); dade::tot_full_dist++;
                            candidate_set.emplace(-d, cand); top_candidates.emplace(d, cand);
                            if (top_candidates.size() > ef) top_candidates.pop();
                            lowerBound = top_candidates.top().first; continue;
                        }
                        if (drift_use_ee_) { d = dade::dist_comp(lowerBound, getDataByInternalId(cand), data_point, 0, 0); if (d < 0) continue; }
                        else { d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_); dade::tot_full_dist++; }
                        if (lowerBound > d) {
                            candidate_set.emplace(-d, cand); top_candidates.emplace(d, cand);
                            if (top_candidates.size() > ef) top_candidates.pop();
                            lowerBound = top_candidates.top().first;
                        }
                    }
                    continue;
                }
                for (size_t j = 1; j <= size; j++) {
                    int cand = *(data + j);
                    if (visited_array[cand] == visited_array_tag) continue;
                    cnt_visit++;
                    visited_array[cand] = visited_array_tag;

                    if (top_candidates.size() < ef) {
                        dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                        dade::tot_full_dist++;
                        candidate_set.emplace(-d, cand);
                        top_candidates.emplace(d, cand);
                        if (top_candidates.size() > ef) top_candidates.pop();
                        lowerBound = top_candidates.top().first;
                        continue;
                    }

                    const char* slot = inline_gate_
                        ? ((const char*) data - offsetLevel0_ + inline_off_ + (j - 1) * inline_slot_)
                        : (drift_slots_ + (size_t)cand * drift_stride_);
                    uint32_t c = *(const uint32_t*)(slot + 8);
                    if (drift_tag_[c] != drift_gen_) {
                        drift_tag_[c] = drift_gen_;
                        const float* cc = drift_cent_ + (size_t)c * Dd;
                        float s2 = 0.f;
                        for (size_t jj = 0; jj < Dd; jj++) { float t = q[jj] - cc[jj]; s2 += t * t; }
                        drift_cnorm2_[c] = s2; drift_cnorm_[c] = std::sqrt(s2);
                        const float* rc = drift_Rc_ + (size_t)c * P;
                        uint64_t* code = drift_ccode_.data() + (size_t)c * NW;
                        for (size_t w = 0; w < NW; w++) code[w] = 0;
                        for (size_t p = 0; p < P; p++)
                            if (drift_Rq_[p] - rc[p] >= 0.f) code[p >> 6] |= (uint64_t(1) << (p & 63));
                        drift_clusters_++;
                    }
                    {
                        const uint64_t* qc = drift_ccode_.data() + (size_t)c * NW;
                        const uint64_t* xc = (const uint64_t*)(slot + 16);
                        int H = 0;
                        for (size_t w = 0; w < NW; w++) H += __builtin_popcountll(qc[w] ^ xc[w]);
                        const float a  = drift_cnorm_[c],  a2 = drift_cnorm2_[c];
                        const float b  = *(const float*)slot, b2 = *(const float*)(slot + 4);
                        float lb = a2 + b2 - 2.f * a * b * drift_coslut_[H];
                        drift_cand_++;
                        if (lb > (float)lowerBound) { drift_pruned_++; continue; }
                    }

                    dist_t d;
                    if (drift_use_ee_) {
                        d = dade::dist_comp(lowerBound, getDataByInternalId(cand), data_point, 0, 0);
                        if (d < 0) continue;
                    } else {
                        d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                        dade::tot_full_dist++;
                    }
                    if (lowerBound > d) {
                        candidate_set.emplace(-d, cand);
                        top_candidates.emplace(d, cand);
                        if (top_candidates.size() > ef) top_candidates.pop();
                        lowerBound = top_candidates.top().first;
                    }
                }
            }
            dade::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            if (drift_plus_) return answers;
            return top_candidates;
        }

        bool         pq_enabled_ = false;
        size_t       pq_m_ = 0, pq_ksub_ = 0, pq_dsub_ = 0, pq_rerank_ = 1000;
        const float* pq_cent_  = nullptr;
        const uint8_t* pq_codes_ = nullptr;
        mutable std::vector<float> pq_lut_;

        void setPQ(size_t m, size_t ksub, size_t dsub, const float* cent,
                   const uint8_t* codes, size_t rerank) {
            pq_m_ = m; pq_ksub_ = ksub; pq_dsub_ = dsub; pq_cent_ = cent;
            pq_codes_ = codes; pq_rerank_ = rerank; pq_enabled_ = true;
            pq_lut_.assign(m * ksub, 0.f);
        }

        template <bool has_deletions, bool collect_metrics = false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerPQ(tableint ep_id, const void *data_point, size_t ef) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            const float* q = (const float*)data_point;
            const size_t m = pq_m_, ksub = pq_ksub_, dsub = pq_dsub_;
            for (size_t j = 0; j < m; j++) {
                const float* qs = q + j * dsub;
                const float* cb = pq_cent_ + j * ksub * dsub;
                float* lut = pq_lut_.data() + j * ksub;
                for (size_t c = 0; c < ksub; c++) {
                    const float* cc = cb + c * dsub; float s = 0.f;
                    for (size_t t = 0; t < dsub; t++) { float d = qs[t] - cc[t]; s += d * d; }
                    lut[c] = s;
                }
            }
            auto adc = [&](tableint id) {
                const uint8_t* code = pq_codes_ + (size_t)id * m;
                float s = 0.f;
                for (size_t j = 0; j < m; j++) s += pq_lut_[j * ksub + code[j]];
                return s;
            };

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            dist_t dist = adc(ep_id);
            dist_t lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            candidate_set.emplace(-dist, ep_id);
            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> cur = candidate_set.top();
                if ((-cur.first) > lowerBound && top_candidates.size() == ef) break;
                candidate_set.pop();
                int *data = (int *) get_linklist0(cur.second);
                size_t size = getListCount((linklistsizeint*)data);
                for (size_t j = 1; j <= size; j++) {
                    int cand = *(data + j);
                    if (visited_array[cand] == visited_array_tag) continue;
                    visited_array[cand] = visited_array_tag;
                    cnt_visit++;
                    dist_t d = adc(cand);
                    if (top_candidates.size() < ef || lowerBound > d) {
                        candidate_set.emplace(-d, cand);
                        top_candidates.emplace(d, cand);
                        if (top_candidates.size() > ef) top_candidates.pop();
                        lowerBound = top_candidates.top().first;
                    }
                }
            }
            visited_list_pool_->releaseVisitedList(vl);
            dade::tot_dist_calculation += cnt_visit;

            std::vector<std::pair<dist_t, tableint>> all;
            all.reserve(top_candidates.size());
            while (!top_candidates.empty()) { all.push_back(top_candidates.top()); top_candidates.pop(); }
            std::sort(all.begin(), all.end(), [](const std::pair<dist_t,tableint>& a, const std::pair<dist_t,tableint>& b){ return a.first < b.first; });
            size_t R = std::min(all.size(), pq_rerank_);
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> out;
            for (size_t i = 0; i < R; i++) {
                dist_t e = fstdistfunc_(data_point, getDataByInternalId(all[i].second), dist_func_param_);
                dade::tot_full_dist++;
                out.emplace(e, all[i].second);
            }
            return out;
        }

        std::mutex global;
        size_t ef_;

        void setEf(size_t ef) {
            ef_ = ef;
        }

        bool      rtiva_enabled_  = false;
        size_t    rtiva_pca_dims_ = 0;
        size_t    rtiva_n_words_  = 0;
        float     rtiva_peff_     = 0.0f;
        float     rtiva_sigma_    = 2.0f;
        float*    rtiva_mean_     = nullptr;
        float*    rtiva_P_        = nullptr;
        float*    rtiva_norm_     = nullptr;
        float*    rtiva_x0_       = nullptr;
        uint64_t* rtiva_hcode_    = nullptr;
        mutable unsigned long long rtiva_tot_cand_   = 0;
        mutable unsigned long long rtiva_tot_pruned_ = 0;

        void loadRTIVASidecar(const std::string& path, float sigma) {
            std::ifstream in(path, std::ios::binary);
            if (!in.is_open())
                throw std::runtime_error("cannot open RTIVA sidecar: " + path);
            int magic, D, pca_dims, N, n_words;
            in.read((char*)&magic,    sizeof(int));
            in.read((char*)&D,        sizeof(int));
            in.read((char*)&pca_dims, sizeof(int));
            in.read((char*)&N,        sizeof(int));
            in.read((char*)&n_words,  sizeof(int));
            if (magic != 0x52544856)
                throw std::runtime_error("bad RTIVA sidecar magic: " + path);
            if ((size_t)N != max_elements_)
                throw std::runtime_error("RTIVA sidecar N mismatch with index");
            in.read((char*)&rtiva_peff_, sizeof(float));
            rtiva_pca_dims_ = pca_dims;
            rtiva_n_words_  = n_words;
            rtiva_sigma_    = sigma;
            rtiva_mean_ = new float[D];
            rtiva_P_    = new float[(size_t)pca_dims * D];
            rtiva_norm_ = new float[N];
            rtiva_x0_   = new float[N];
            rtiva_hcode_= new uint64_t[(size_t)N * n_words];
            in.read((char*)rtiva_mean_, (size_t)D * sizeof(float));
            in.read((char*)rtiva_P_,    (size_t)pca_dims * D * sizeof(float));
            std::vector<float> lambda(pca_dims);
            in.read((char*)lambda.data(), (size_t)pca_dims * sizeof(float));
            for (int i = 0; i < N; i++) {
                in.read((char*)&rtiva_norm_[i], sizeof(float));
                in.read((char*)&rtiva_x0_[i],   sizeof(float));
                in.read((char*)(rtiva_hcode_ + (size_t)i * n_words),
                        (size_t)n_words * sizeof(uint64_t));
            }
            rtiva_enabled_ = true;
            std::cerr << "RTIVA sidecar loaded: N=" << N << " D=" << D
                      << " pca_dims=" << pca_dims << " P_eff=" << rtiva_peff_
                      << " sigma=" << sigma << std::endl;
        }

        bool   rtiva_v2_enabled_ = false;
        float* rtiva_mu_y_       = nullptr;

        void loadRTIVAv2Sidecar(const std::string& path, float sigma) {
            std::ifstream in(path, std::ios::binary);
            if (!in.is_open())
                throw std::runtime_error("cannot open RTIVA-v2 sidecar: " + path);
            int magic, D, pca_dims, N, n_words;
            in.read((char*)&magic,    sizeof(int));
            in.read((char*)&D,        sizeof(int));
            in.read((char*)&pca_dims, sizeof(int));
            in.read((char*)&N,        sizeof(int));
            in.read((char*)&n_words,  sizeof(int));
            if (magic != 0x52544832)
                throw std::runtime_error("bad RTIVA-v2 sidecar magic: " + path);
            if ((size_t)N != max_elements_)
                throw std::runtime_error("RTIVA-v2 sidecar N mismatch with index");
            in.read((char*)&rtiva_peff_, sizeof(float));
            rtiva_pca_dims_ = pca_dims;
            rtiva_n_words_  = n_words;
            rtiva_sigma_    = sigma;
            rtiva_mu_y_ = new float[D];
            rtiva_norm_ = new float[N];
            rtiva_x0_   = new float[N];
            rtiva_hcode_= new uint64_t[(size_t)N * n_words];
            in.read((char*)rtiva_mu_y_, (size_t)D * sizeof(float));
            for (int i = 0; i < N; i++) {
                in.read((char*)&rtiva_norm_[i], sizeof(float));
                in.read((char*)&rtiva_x0_[i],   sizeof(float));
                in.read((char*)(rtiva_hcode_ + (size_t)i * n_words),
                        (size_t)n_words * sizeof(uint64_t));
            }
            rtiva_v2_enabled_ = true;
            std::cerr << "RTIVA-v2 sidecar loaded: N=" << N << " D=" << D
                      << " pca_dims=" << pca_dims << " P_eff=" << rtiva_peff_
                      << " sigma=" << sigma << std::endl;
        }

        template <bool has_deletions, bool collect_metrics = false>
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>>
        searchBaseLayerRTIVAv2(tableint ep_id, const void *data_point, size_t ef, size_t k) const {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> answers;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

            const size_t P  = rtiva_pca_dims_;
            const size_t NW = rtiva_n_words_;
            const float* q  = (const float*)data_point;

            std::vector<float> projq(P, 0.0f);
            for (size_t i = 0; i < P; i++) projq[i] = q[i] - rtiva_mu_y_[i];
            float norm2_q = 0, l1_q = 0;
            for (size_t i = 0; i < P; i++) { norm2_q += projq[i]*projq[i]; l1_q += std::fabs(projq[i]); }
            float norm_q  = std::sqrt(norm2_q);
            float sqrt_p  = std::sqrt((float)P);
            float x0_q    = (norm_q > 1e-12f) ? l1_q / (sqrt_p * norm_q) : 0.0f;
            std::vector<uint64_t> qbits(NW, 0);
            for (size_t i = 0; i < P; i++)
                if (projq[i] >= 0.0f) qbits[i >> 6] |= (uint64_t(1) << (i & 63));

            const float sigma   = rtiva_sigma_;
            const float delta_g = sigma * (float)M_PI / (2.0f * std::sqrt(std::max(rtiva_peff_, 1.0f)));

            dist_t lowerBound;
            dist_t lowerBoundcan;
            {
                dist_t d0 = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
                dade::tot_full_dist++;
                lowerBound    = d0;
                lowerBoundcan = d0;
                answers.emplace(d0, ep_id);
                top_candidates.emplace(d0, ep_id);
                candidate_set.emplace(-d0, ep_id);
            }
            visited_array[ep_id] = visited_array_tag;
            int cnt_visit = 0;

            while (!candidate_set.empty()) {
                std::pair<dist_t, tableint> cur = candidate_set.top();
                if ((-cur.first) > top_candidates.top().first && (top_candidates.size() == ef || has_deletions == false)) break;
                candidate_set.pop();

                tableint curNode = cur.second;
                int *data = (int*) get_linklist0(curNode);
                size_t size = getListCount((linklistsizeint*)data);
                if (collect_metrics) { metric_hops++; metric_distance_computations += size; }

                for (size_t j = 1; j <= size; j++) {
                    int cand = *(data + j);
                    if (visited_array[cand] == visited_array_tag) continue;
                    cnt_visit++;
                    visited_array[cand] = visited_array_tag;

                    if (answers.size() < k) {
                        dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                        dade::tot_full_dist++;
                        candidate_set.emplace(-d, cand);
                        top_candidates.emplace(d, cand);
                        answers.emplace(d, cand);
                        if (!answers.empty())        lowerBound    = answers.top().first;
                        if (!top_candidates.empty()) lowerBoundcan = top_candidates.top().first;
                        continue;
                    }

                    rtiva_tot_cand_++;
                    const uint64_t* xb = rtiva_hcode_ + (size_t)cand * NW;
                    int H = 0;
                    for (size_t w = 0; w < NW; w++)
                        H += __builtin_popcountll(qbits[w] ^ xb[w]);
                    float nx     = rtiva_norm_[cand];
                    float x0_use = std::min(x0_q, rtiva_x0_[cand]);
                    float peff_x = (float)P * ((float)M_PI / 2.0f) * x0_use * x0_use;
                    float delta  = (peff_x > rtiva_peff_)
                                   ? sigma * (float)M_PI / (2.0f * std::sqrt(peff_x))
                                   : delta_g;
                    float angle  = (float)M_PI * (float)H / (float)P - delta;
                    float cos_ub = (angle <= 0.0f) ? 1.0f : std::cos(angle);
                    float d2_lb  = norm2_q + nx*nx - 2.0f*norm_q*nx*cos_ub;

                    if (d2_lb > lowerBound) {
                        rtiva_tot_pruned_++;
                        if (top_candidates.size() < ef || lowerBoundcan > d2_lb) {
                            top_candidates.emplace(d2_lb, cand);
                            candidate_set.emplace(-d2_lb, cand);
                        }
                        if (top_candidates.size() > ef) top_candidates.pop();
                        if (!top_candidates.empty()) lowerBoundcan = top_candidates.top().first;
                        continue;
                    }

                    dist_t d = dade::dist_comp(lowerBound,
                                               getDataByInternalId(cand),
                                               data_point, 0, 0);
                    if (d >= 0) {
                        candidate_set.emplace(-d, cand);
                        top_candidates.emplace(d, cand);
                        answers.emplace(d, cand);
                        if (top_candidates.size() > ef) top_candidates.pop();
                        if (answers.size() > k)        answers.pop();
                        if (!answers.empty())        lowerBound    = answers.top().first;
                        if (!top_candidates.empty()) lowerBoundcan = top_candidates.top().first;
                    } else {
                        if (top_candidates.size() < ef || lowerBoundcan > -d) {
                            top_candidates.emplace(-d, cand);
                            candidate_set.emplace(d, cand);
                        }
                        if (top_candidates.size() > ef) top_candidates.pop();
                        if (!top_candidates.empty()) lowerBoundcan = top_candidates.top().first;
                    }
                }
            }
            dade::tot_dist_calculation += cnt_visit;
            visited_list_pool_->releaseVisitedList(vl);
            return answers;
        }


        std::priority_queue<std::pair<dist_t, tableint>> searchKnnInternal(void *query_data, int k) {
            std::priority_queue<std::pair<dist_t, tableint  >> top_candidates;
            if (cur_element_count == 0) return top_candidates;
            tableint currObj = enterpoint_node_;
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

            for (size_t level = maxlevel_; level > 0; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    int *data;
                    data = (int *) get_linklist(currObj,level);
                    int size = getListCount(data);
                    tableint *datal = (tableint *) (data + 1);
                    for (int i = 0; i < size; i++) {
                        tableint cand = datal[i];
                        if (cand < 0 || cand > max_elements_)
                            throw std::runtime_error("cand error");
                        dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }

            if (num_deleted_) {
                std::priority_queue<std::pair<dist_t, tableint  >> top_candidates1=searchBaseLayerST<true>(currObj, query_data,
                                                                                                           ef_);
                top_candidates.swap(top_candidates1);
            }
            else{
                std::priority_queue<std::pair<dist_t, tableint  >> top_candidates1=searchBaseLayerST<false>(currObj, query_data,
                                                                                                            ef_);
                top_candidates.swap(top_candidates1);
            }

            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            return top_candidates;
        };

        void resizeIndex(size_t new_max_elements){
            if (new_max_elements<cur_element_count)
                throw std::runtime_error("Cannot resize, max element is less than the current number of elements");


            delete visited_list_pool_;
            visited_list_pool_ = new VisitedListPool(1, new_max_elements);


            element_levels_.resize(new_max_elements);

            std::vector<std::mutex>(new_max_elements).swap(link_list_locks_);

            char * data_level0_memory_new = (char *) realloc(data_level0_memory_, new_max_elements * size_data_per_element_);
            if (data_level0_memory_new == nullptr)
                throw std::runtime_error("Not enough memory: resizeIndex failed to allocate base layer");
            data_level0_memory_ = data_level0_memory_new;

            char ** linkLists_new = (char **) realloc(linkLists_, sizeof(void *) * new_max_elements);
            if (linkLists_new == nullptr)
                throw std::runtime_error("Not enough memory: resizeIndex failed to allocate other layers");
            linkLists_ = linkLists_new;

            max_elements_ = new_max_elements;
        }

        void saveIndex(const std::string &location) {
            std::ofstream output(location, std::ios::binary);
            std::streampos position;

            writeBinaryPOD(output, offsetLevel0_);
            writeBinaryPOD(output, max_elements_);
            writeBinaryPOD(output, cur_element_count);
            writeBinaryPOD(output, size_data_per_element_);
            writeBinaryPOD(output, label_offset_);
            writeBinaryPOD(output, offsetData_);
            writeBinaryPOD(output, maxlevel_);
            writeBinaryPOD(output, enterpoint_node_);
            writeBinaryPOD(output, maxM_);

            writeBinaryPOD(output, maxM0_);
            writeBinaryPOD(output, M_);
            writeBinaryPOD(output, mult_);
            writeBinaryPOD(output, ef_construction_);

            output.write(data_level0_memory_, cur_element_count * size_data_per_element_);

            for (size_t i = 0; i < cur_element_count; i++) {
                unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
                writeBinaryPOD(output, linkListSize);
                if (linkListSize)
                    output.write(linkLists_[i], linkListSize);
            }
            output.close();
        }

        void loadIndex(const std::string &location, SpaceInterface<dist_t> *s, size_t max_elements_i=0) {
            std::ifstream input(location, std::ios::binary);

            if (!input.is_open())
                throw std::runtime_error("Cannot open file");

            input.seekg(0,input.end);
            std::streampos total_filesize=input.tellg();
            input.seekg(0,input.beg);

            readBinaryPOD(input, offsetLevel0_);
            readBinaryPOD(input, max_elements_);
            readBinaryPOD(input, cur_element_count);

            size_t max_elements = max_elements_i;
            if(max_elements < cur_element_count)
                max_elements = max_elements_;
            max_elements_ = max_elements;
            readBinaryPOD(input, size_data_per_element_);
            readBinaryPOD(input, label_offset_);
            readBinaryPOD(input, offsetData_);
            readBinaryPOD(input, maxlevel_);
            readBinaryPOD(input, enterpoint_node_);

            readBinaryPOD(input, maxM_);
            readBinaryPOD(input, maxM0_);
            readBinaryPOD(input, M_);
            readBinaryPOD(input, mult_);
            readBinaryPOD(input, ef_construction_);


            data_size_ = s->get_data_size();
            fstdistfunc_ = s->get_dist_func();
            dist_func_param_ = s->get_dist_func_param();

            auto pos=input.tellg();



            input.seekg(cur_element_count * size_data_per_element_,input.cur);
            for (size_t i = 0; i < cur_element_count; i++) {
                if(input.tellg() < 0 || input.tellg()>=total_filesize){
                    throw std::runtime_error("Index seems to be corrupted or unsupported");
                }

                unsigned int linkListSize;
                readBinaryPOD(input, linkListSize);
                if (linkListSize != 0) {
                    input.seekg(linkListSize,input.cur);
                }
            }

            if(input.tellg()!=total_filesize)
                throw std::runtime_error("Index seems to be corrupted or unsupported");

            input.clear();


            input.seekg(pos,input.beg);

            data_level0_memory_ = (char *) malloc(max_elements * size_data_per_element_);
            if (data_level0_memory_ == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate level0");
            input.read(data_level0_memory_, cur_element_count * size_data_per_element_);

            size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);

            size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
            std::vector<std::mutex>(max_elements).swap(link_list_locks_);
            std::vector<std::mutex>(max_update_element_locks).swap(link_list_update_locks_);

            visited_list_pool_ = new VisitedListPool(1, max_elements);

            linkLists_ = (char **) malloc(sizeof(void *) * max_elements);
            if (linkLists_ == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklists");
            element_levels_ = std::vector<int>(max_elements);
            revSize_ = 1.0 / mult_;
            ef_ = 10;
            for (size_t i = 0; i < cur_element_count; i++) {
                label_lookup_[getExternalLabel(i)]=i;
                unsigned int linkListSize;
                readBinaryPOD(input, linkListSize);
                if (linkListSize == 0) {
                    element_levels_[i] = 0;

                    linkLists_[i] = nullptr;
                } else {
                    element_levels_[i] = linkListSize / size_links_per_element_;
                    linkLists_[i] = (char *) malloc(linkListSize);
                    if (linkLists_[i] == nullptr)
                        throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklist");
                    input.read(linkLists_[i], linkListSize);
                }
            }

            for (size_t i = 0; i < cur_element_count; i++) {
                if(isMarkedDeleted(i))
                    num_deleted_ += 1;
            }

            input.close();

            return;
        }

        template<typename data_t>
        std::vector<data_t> getDataByLabel(labeltype label) const
        {
            tableint label_c;
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end() || isMarkedDeleted(search->second)) {
                throw std::runtime_error("Label not found");
            }
            label_c = search->second;

            char* data_ptrv = getDataByInternalId(label_c);
            size_t dim = *((size_t *) dist_func_param_);
            std::vector<data_t> data;
            data_t* data_ptr = (data_t*) data_ptrv;
            for (int i = 0; i < dim; i++) {
                data.push_back(*data_ptr);
                data_ptr += 1;
            }
            return data;
        }

        static const unsigned char DELETE_MARK = 0x01;
        void markDelete(labeltype label)
        {
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end()) {
                throw std::runtime_error("Label not found");
            }
            tableint internalId = search->second;
            markDeletedInternal(internalId);
        }

        void markDeletedInternal(tableint internalId) {
            assert(internalId < cur_element_count);
            if (!isMarkedDeleted(internalId))
            {
                unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId))+2;
                *ll_cur |= DELETE_MARK;
                num_deleted_ += 1;
            }
            else
            {
                throw std::runtime_error("The requested to delete element is already deleted");
            }
        }

        void unmarkDelete(labeltype label)
        {
            auto search = label_lookup_.find(label);
            if (search == label_lookup_.end()) {
                throw std::runtime_error("Label not found");
            }
            tableint internalId = search->second;
            unmarkDeletedInternal(internalId);
        }

        void unmarkDeletedInternal(tableint internalId) {
            assert(internalId < cur_element_count);
            if (isMarkedDeleted(internalId))
            {
                unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId))+2;
                *ll_cur &= ~DELETE_MARK;
                num_deleted_ -= 1;
            }
            else
            {
                throw std::runtime_error("The requested to undelete element is not deleted");
            }
        }

        bool isMarkedDeleted(tableint internalId) const {
            unsigned char *ll_cur = ((unsigned char*)get_linklist0(internalId))+2;
            return *ll_cur & DELETE_MARK;
        }

        unsigned short int getListCount(linklistsizeint * ptr) const {
            return *((unsigned short int *)ptr);
        }

        void setListCount(linklistsizeint * ptr, unsigned short int size) const {
            *((unsigned short int*)(ptr))=*((unsigned short int *)&size);
        }

        void addPoint(const void *data_point, labeltype label) {
            addPoint(data_point, label,-1);
        }

        void updatePoint(const void *dataPoint, tableint internalId, float updateNeighborProbability) {
            memcpy(getDataByInternalId(internalId), dataPoint, data_size_);

            int maxLevelCopy = maxlevel_;
            tableint entryPointCopy = enterpoint_node_;
            if (entryPointCopy == internalId && cur_element_count == 1)
                return;

            int elemLevel = element_levels_[internalId];
            std::uniform_real_distribution<float> distribution(0.0, 1.0);
            for (int layer = 0; layer <= elemLevel; layer++) {
                std::unordered_set<tableint> sCand;
                std::unordered_set<tableint> sNeigh;
                std::vector<tableint> listOneHop = getConnectionsWithLock(internalId, layer);
                if (listOneHop.size() == 0)
                    continue;

                sCand.insert(internalId);

                for (auto&& elOneHop : listOneHop) {
                    sCand.insert(elOneHop);

                    if (distribution(update_probability_generator_) > updateNeighborProbability)
                        continue;

                    sNeigh.insert(elOneHop);

                    std::vector<tableint> listTwoHop = getConnectionsWithLock(elOneHop, layer);
                    for (auto&& elTwoHop : listTwoHop) {
                        sCand.insert(elTwoHop);
                    }
                }

                for (auto&& neigh : sNeigh) {

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                    size_t size = sCand.find(neigh) == sCand.end() ? sCand.size() : sCand.size() - 1;
                    size_t elementsToKeep = std::min(ef_construction_, size);
                    for (auto&& cand : sCand) {
                        if (cand == neigh)
                            continue;

                        dist_t distance = fstdistfunc_(getDataByInternalId(neigh), getDataByInternalId(cand), dist_func_param_);
                        if (candidates.size() < elementsToKeep) {
                            candidates.emplace(distance, cand);
                        } else {
                            if (distance < candidates.top().first) {
                                candidates.pop();
                                candidates.emplace(distance, cand);
                            }
                        }
                    }

                    getNeighborsByHeuristic2(candidates, layer == 0 ? maxM0_ : maxM_);

                    {
                        std::unique_lock <std::mutex> lock(link_list_locks_[neigh]);
                        linklistsizeint *ll_cur;
                        ll_cur = get_linklist_at_level(neigh, layer);
                        size_t candSize = candidates.size();
                        setListCount(ll_cur, candSize);
                        tableint *data = (tableint *) (ll_cur + 1);
                        for (size_t idx = 0; idx < candSize; idx++) {
                            data[idx] = candidates.top().second;
                            candidates.pop();
                        }
                    }
                }
            }

            repairConnectionsForUpdate(dataPoint, entryPointCopy, internalId, elemLevel, maxLevelCopy);
        };

        void repairConnectionsForUpdate(const void *dataPoint, tableint entryPointInternalId, tableint dataPointInternalId, int dataPointLevel, int maxLevel) {
            tableint currObj = entryPointInternalId;
            if (dataPointLevel < maxLevel) {
                dist_t curdist = fstdistfunc_(dataPoint, getDataByInternalId(currObj), dist_func_param_);
                for (int level = maxLevel; level > dataPointLevel; level--) {
                    bool changed = true;
                    while (changed) {
                        changed = false;
                        unsigned int *data;
                        std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                        data = get_linklist_at_level(currObj,level);
                        int size = getListCount(data);
                        tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
#endif
                        for (int i = 0; i < size; i++) {
#ifdef USE_SSE
#endif
                            tableint cand = datal[i];
                            dist_t d = fstdistfunc_(dataPoint, getDataByInternalId(cand), dist_func_param_);
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }

            if (dataPointLevel > maxLevel)
                throw std::runtime_error("Level of item to be updated cannot be bigger than max level");

            for (int level = dataPointLevel; level >= 0; level--) {
                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> topCandidates = searchBaseLayer(
                        currObj, dataPoint, level);

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> filteredTopCandidates;
                while (topCandidates.size() > 0) {
                    if (topCandidates.top().second != dataPointInternalId)
                        filteredTopCandidates.push(topCandidates.top());

                    topCandidates.pop();
                }

                if (filteredTopCandidates.size() > 0) {
                    bool epDeleted = isMarkedDeleted(entryPointInternalId);
                    if (epDeleted) {
                        filteredTopCandidates.emplace(fstdistfunc_(dataPoint, getDataByInternalId(entryPointInternalId), dist_func_param_), entryPointInternalId);
                        if (filteredTopCandidates.size() > ef_construction_)
                            filteredTopCandidates.pop();
                    }

                    currObj = mutuallyConnectNewElement(dataPoint, dataPointInternalId, filteredTopCandidates, level, true);
                }
            }
        }

        std::vector<tableint> getConnectionsWithLock(tableint internalId, int level) {
            std::unique_lock <std::mutex> lock(link_list_locks_[internalId]);
            unsigned int *data = get_linklist_at_level(internalId, level);
            int size = getListCount(data);
            std::vector<tableint> result(size);
            tableint *ll = (tableint *) (data + 1);
            memcpy(result.data(), ll,size * sizeof(tableint));
            return result;
        };

        tableint addPoint(const void *data_point, labeltype label, int level) {

            tableint cur_c = 0;
            {
                std::unique_lock <std::mutex> templock_curr(cur_element_count_guard_);
                auto search = label_lookup_.find(label);
                if (search != label_lookup_.end()) {
                    tableint existingInternalId = search->second;
                    templock_curr.unlock();

                    std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(existingInternalId & (max_update_element_locks - 1))]);

                    if (isMarkedDeleted(existingInternalId)) {
                        unmarkDeletedInternal(existingInternalId);
                    }
                    updatePoint(data_point, existingInternalId, 1.0);
                    
                    return existingInternalId;
                }

                if (cur_element_count >= max_elements_) {
                    throw std::runtime_error("The number of elements exceeds the specified limit");
                };

                cur_c = cur_element_count;
                cur_element_count++;
                label_lookup_[label] = cur_c;
            }

            std::unique_lock <std::mutex> lock_el_update(link_list_update_locks_[(cur_c & (max_update_element_locks - 1))]);
            std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
            int curlevel = getRandomLevel(mult_);
            if (level > 0)
                curlevel = level;

            element_levels_[cur_c] = curlevel;


            std::unique_lock <std::mutex> templock(global);
            int maxlevelcopy = maxlevel_;
            if (curlevel <= maxlevelcopy)
                templock.unlock();
            tableint currObj = enterpoint_node_;
            tableint enterpoint_copy = enterpoint_node_;


            memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

            memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
            memcpy(getDataByInternalId(cur_c), data_point, data_size_);


            if (curlevel) {
                linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
                if (linkLists_[cur_c] == nullptr)
                    throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
                memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
            }

            if ((signed)currObj != -1) {

                if (curlevel < maxlevelcopy) {

                    dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                    for (int level = maxlevelcopy; level > curlevel; level--) {


                        bool changed = true;
                        while (changed) {
                            changed = false;
                            unsigned int *data;
                            std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                            data = get_linklist(currObj,level);
                            int size = getListCount(data);

                            tableint *datal = (tableint *) (data + 1);
                            for (int i = 0; i < size; i++) {
                                tableint cand = datal[i];
                                if (cand < 0 || cand > max_elements_)
                                    throw std::runtime_error("cand error");
                                dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                                if (d < curdist) {
                                    curdist = d;
                                    currObj = cand;
                                    changed = true;
                                }
                            }
                        }
                    }
                }

                bool epDeleted = isMarkedDeleted(enterpoint_copy);
                for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                    if (level > maxlevelcopy || level < 0)
                        throw std::runtime_error("Level error");

                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                            currObj, data_point, level);
                    if (epDeleted) {
                        top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                        if (top_candidates.size() > ef_construction_)
                            top_candidates.pop();
                    }
                    currObj = mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
                }


            } else {
                enterpoint_node_ = 0;
                maxlevel_ = curlevel;

            }

            if (curlevel > maxlevelcopy) {
                enterpoint_node_ = cur_c;
                maxlevel_ = curlevel;
            }
            return cur_c;
        };

        std::priority_queue<std::pair<dist_t, labeltype >>
        searchKnn(void *query_data, size_t k, int adaptive=0) const {
            
            std::priority_queue<std::pair<dist_t, labeltype >> result;
            if (cur_element_count == 0) return result;

            tableint currObj = enterpoint_node_;
#ifdef COUNT_DIST_TIME
            StopW stopw = StopW();
#endif
            dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);
#ifdef COUNT_DIST_TIME
            dade::distance_time += stopw.getElapsedTimeMicro();
#endif
            dade::tot_dist_calculation ++;
            for (int level = maxlevel_; level > 0; level--) {
                
                bool changed = true;
                while (changed) {
                    
                    changed = false;
                    unsigned int *data;

                    data = (unsigned int *) get_linklist(currObj, level);
                    int size = getListCount(data);
                    metric_hops++;
                    metric_distance_computations+=size;

                    tableint *datal = (tableint *) (data + 1);
                    for (int i = 0; i < size; i++) {
                        tableint cand = datal[i];
                        if (cand < 0 || cand > max_elements_)
                            throw std::runtime_error("cand error");
                        dade::tot_dist_calculation ++;
                        if(adaptive == 1 || adaptive == 2 || (adaptive == 7 && drift_upper_ee_)){
#ifdef COUNT_DIST_TIME
                            StopW stopw = StopW();
#endif
                            dist_t d = dade::dist_comp(curdist, getDataByInternalId(cand), query_data, 0, 0);
#ifdef COUNT_DIST_TIME
                            dade::distance_time += stopw.getElapsedTimeMicro();
#endif
                            if(d > 0){
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                        else {
#ifdef COUNT_DIST_TIME
                            StopW stopw = StopW();
#endif
                            dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);
#ifdef COUNT_DIST_TIME
                            dade::distance_time += stopw.getElapsedTimeMicro();
#endif
                            dade::tot_full_dist ++;
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>> top_candidates;
            
            if (num_deleted_) {
                if(adaptive == 1) top_candidates=searchBaseLayerADstar<true,true>(currObj, query_data, std::max(ef_, k), k);
                else if(adaptive == 2) top_candidates=searchBaseLayerAD<true,true>(currObj, query_data, std::max(ef_, k));
                else if(adaptive == 3) top_candidates=searchBaseLayerRTIVA<true,true>(currObj, query_data, std::max(ef_, k));
                else if(adaptive == 5) top_candidates=searchBaseLayerRTIVAv2<true,true>(currObj, query_data, std::max(ef_, k), k);
                else if(adaptive == 7) top_candidates=searchBaseLayerDRIFT<true,true>(currObj, query_data, std::max(ef_, k));
                else if(adaptive == 8) top_candidates=searchBaseLayerPQ<true,true>(currObj, query_data, std::max(ef_, k));
                else if(adaptive == 12) top_candidates=searchBaseLayerVP<true,true>(currObj, query_data, std::max(ef_, k));
                else top_candidates=searchBaseLayerST<true,true>(currObj, query_data, std::max(ef_, k));
            }
            else{
                if(adaptive == 1) top_candidates=searchBaseLayerADstar<true,true>(currObj, query_data, std::max(ef_, k), k);
                else if(adaptive == 2) top_candidates=searchBaseLayerAD<true,true>(currObj, query_data, std::max(ef_, k));
                else if(adaptive == 3) top_candidates=searchBaseLayerRTIVA<false,true>(currObj, query_data, std::max(ef_, k));
                else if(adaptive == 5) top_candidates=searchBaseLayerRTIVAv2<false,true>(currObj, query_data, std::max(ef_, k), k);
                else if(adaptive == 7) top_candidates=searchBaseLayerDRIFT<false,true>(currObj, query_data, std::max(ef_, k));
                else if(adaptive == 8) top_candidates=searchBaseLayerPQ<false,true>(currObj, query_data, std::max(ef_, k));
                else if(adaptive == 12) top_candidates=searchBaseLayerVP<false,true>(currObj, query_data, std::max(ef_, k));
                else top_candidates=searchBaseLayerST<false,true>(currObj, query_data, std::max(ef_, k));
            }

            while (top_candidates.size() > k) {
                top_candidates.pop();
            }
            while (top_candidates.size() > 0) {
                std::pair<dist_t, tableint> rez = top_candidates.top();
                result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
                top_candidates.pop();
            }
            return result;
        };

        void checkIntegrity(){
            int connections_checked=0;
            std::vector <int > inbound_connections_num(cur_element_count,0);
            for(int i = 0;i < cur_element_count; i++){
                for(int l = 0;l <= element_levels_[i]; l++){
                    linklistsizeint *ll_cur = get_linklist_at_level(i,l);
                    int size = getListCount(ll_cur);
                    tableint *data = (tableint *) (ll_cur + 1);
                    std::unordered_set<tableint> s;
                    for (int j=0; j<size; j++){
                        assert(data[j] > 0);
                        assert(data[j] < cur_element_count);
                        assert (data[j] != i);
                        inbound_connections_num[data[j]]++;
                        s.insert(data[j]);
                        connections_checked++;

                    }
                    assert(s.size() == size);
                }
            }
            if(cur_element_count > 1){
                int min1=inbound_connections_num[0], max1=inbound_connections_num[0];
                for(int i=0; i < cur_element_count; i++){
                    assert(inbound_connections_num[i] > 0);
                    min1=std::min(inbound_connections_num[i],min1);
                    max1=std::max(inbound_connections_num[i],max1);
                }
                std::cout << "Min inbound: " << min1 << ", Max inbound:" << max1 << "\n";
            }
            std::cout << "integrity ok, checked " << connections_checked << " connections\n";

        }

    };

}
