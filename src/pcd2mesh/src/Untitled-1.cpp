#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/search/impl/kdtree.hpp>
#include <pcl/search/kdtree.h>
#include <pcl/features/normal_3d.h>
#include <pcl/gpu/features/features.hpp>

#include <chrono>
#include <vector>

int main()
{
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud (new pcl::PointCloud<pcl::PointXYZ>);
    pcl::io::loadPCDFile ("your_pointcloud_file.pcd", *cloud);
    
    // -------------------- cpu --------------------------------------
    auto t1 = std::chrono::high_resolution_clock::now();
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree (new pcl::search::KdTree<pcl::PointXYZ> ());
   
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;

    ne.setInputCloud (cloud); 
    ne.setSearchMethod (tree);
    ne.setRadiusSearch (0.03);

    pcl::PointCloud<pcl::Normal>::Ptr cloud_normals (new pcl::PointCloud<pcl::Normal>);
    
    ne.compute (*cloud_normals);

    auto t2 = std::chrono::high_resolution_clock::now();
    double time = std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count() / 1e6;

    std::cout << std::endl << "cpu use :" << time << "[msec] " << std::endl;



    //  -----------------------gpu------------------------------------

    t1 = std::chrono::high_resolution_clock::now();
    pcl::gpu::NormalEstimation::PointCloud gpuCloud;

    gpuCloud.upload(cloud->points);

	pcl::KdTreeFLANN<pcl::PointXYZ>::Ptr kdtree(new pcl::KdTreeFLANN<pcl::PointXYZ>);
	kdtree->setInputCloud(cloud);

	size_t cloud_size = cloud->points.size();

	std::vector<float> dists;
	std::vector<std::vector<int>> neighbors_all;
	std::vector<int> sizes;
	neighbors_all.resize(cloud_size);
	sizes.resize(cloud_size);
        #pragma omp parallel for
	for (int i = 0; i < cloud_size; ++i)
	{
		kdtree->nearestKSearch(cloud->points[i], 20, neighbors_all[i], dists);
		sizes[i]=(int)neighbors_all[i].size();
	}
	int max_nn_size = *max_element(sizes.begin(), sizes.end());
	std::vector<int> temp_neighbors_all(max_nn_size * cloud->size());
	pcl::gpu::PtrStep<int> ps(&temp_neighbors_all[0], max_nn_size * pcl::gpu::PtrStep<int>::elem_size);
	for (size_t i = 0; i < cloud->size(); ++i)
		std::copy(neighbors_all[i].begin(), neighbors_all[i].end(), ps.ptr(i));

	pcl::gpu::NeighborIndices indices;
	indices.upload(temp_neighbors_all, sizes, max_nn_size);

	pcl::gpu::NormalEstimation::Normals normals;

	pcl::gpu::NormalEstimation::computeNormals(gpuCloud, indices, normals);
    
    t2 = std::chrono::high_resolution_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count() / 1e6;

    std::cout << std::endl << "gpu use :" << time << "[msec] " << std::endl;

}