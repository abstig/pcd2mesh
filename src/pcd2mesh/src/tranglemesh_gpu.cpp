#include "ros/ros.h"
#include "std_msgs/String.h"
#include "iostream"
#include "sstream"
#include "pcl/point_cloud.h"
#include "pcl/point_types.h"
#include "pcl_conversions/pcl_conversions.h"
#include "pcl/io/pcd_io.h"
#include "pcl/search/kdtree.h"
#include "pcl/io/ply_io.h"
#include "vector"
#include "chrono"
#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>

//贪婪三角化
#include "pcl/features/normal_3d.h"
#include "pcl/surface/gp3.h"

//最小二乘平滑处理
// #include "pcl/kdtree/kdtree_flann.h"早期的kdtree，已经有点不兼容了，不使用
#include "pcl/surface/mls.h"
#include "pcl/search/kdtree.h"

//filter
#include "pcl/filters/voxel_grid.h"                  //体素滤波
#include "pcl/filters/bilateral.h"
#include "pcl/filters/impl/bilateral.hpp"            //双边滤波
#include "pcl/filters/passthrough.h"                 //直通滤波
#include "pcl/filters/radius_outlier_removal.h"      //半径滤波
#include "pcl/filters/statistical_outlier_removal.h" //统计滤波
#include "pcl/filters/uniform_sampling.h"            //随机采样
#include "pcl/filters/conditional_removal.h"         //条件滤波
#include "CSF.h"                                     //csf滤波

//gpu和cuda的部分，加速法线计算和直通体素滤波效率
#include "pcl/gpu/octree/octree.hpp"
#include "pcl/gpu/features/features.hpp"
#include "cuda_runtime.h"
#include "cudaFilter.h"
#include "pcl/search/impl/kdtree.hpp"

typedef pcl::PointXYZ PointT;
typedef pcl::PointXYZI PointI;
typedef pcl::PointNormal PointTN;
typedef pcl::Normal PointN;
typedef pcl::PointXYZINormal PointIN;
// typedef csf::PointCloud csf;

int modol_int;
char modol;
const std::string read_backname = ".pcd";
const std::string save_backname = ".ply";
std::string file_directory;
std::string save_path;
double mlsradius = 0.03;
float downlimits = 0.3;
float uplimits = 2.0;
double radius = 0.1;
float inradius = 10;
float leaf = 0.01f;
float meank = 50;
float stddewmuthresh = 1.0;
float resolution = 1.0;
float threshold = 3;
float rigidness = 0.5;
float time_step = 0.65;
int ksearch = 20;
double Mu = 2.5;
int nearneighbor = 100;
double gp3radius = 0.2;
int dim = 2;
double normal_radius = -1.0;
bool auto_tune = true;
bool debug_dump_intermediate = false;
std::string debug_dump_path;
int mls_threads = 0;
int spacing_sample_points = 20000;

std::string joinpath(const std::string &folder, const std::string &filename)
{
    if (folder.empty())
    {
        return filename;
    }
    if (folder.back() == '/')
    {
        return folder + filename;
    }
    return folder + "/" + filename;
}

double estimatemeanspacing(pcl::PointCloud<PointT>::Ptr &cloud, pcl::search::KdTree<PointT>::Ptr &kdtree, std::size_t max_samples)
{
    if (!cloud || cloud->size() < 3)
    {
        return 0.0;
    }

    kdtree->setInputCloud(cloud);
    const std::size_t sample_cap = std::max<std::size_t>(1, max_samples);
    const std::size_t step = std::max<std::size_t>(1, cloud->size() / sample_cap);

    std::vector<int> indices(2);
    std::vector<float> sqr_dists(2);
    double distance_sum = 0.0;
    std::size_t valid_count = 0;

    for (std::size_t i = 0; i < cloud->size(); i += step)
    {
        const auto &pt = cloud->points[i];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
        {
            continue;
        }

        const int found = kdtree->nearestKSearch(pt, 2, indices, sqr_dists);
        if (found == 2 && std::isfinite(sqr_dists[1]) && sqr_dists[1] > 1e-12f)
        {
            distance_sum += std::sqrt(static_cast<double>(sqr_dists[1]));
            ++valid_count;
        }
    }

    if (valid_count == 0)
    {
        return 0.0;
    }

    return distance_sum / static_cast<double>(valid_count);
}

std::size_t buildnormalcloud(const pcl::PointCloud<PointI>::Ptr &inputcloud, const pcl::PointCloud<PointN>::Ptr &cpu_normals, pcl::PointCloud<PointIN>::Ptr &normal_cloud)
{
    normal_cloud->clear();
    normal_cloud->reserve(inputcloud->size());
    std::size_t invalid_normal_count = 0;

    const std::size_t pair_size = std::min(inputcloud->size(), cpu_normals->size());
    for (std::size_t i = 0; i < pair_size; ++i)
    {
        const auto &pt = inputcloud->points[i];
        const auto &n = cpu_normals->points[i];

        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
        {
            continue;
        }

        const float norm_sq = n.normal_x * n.normal_x + n.normal_y * n.normal_y + n.normal_z * n.normal_z;
        if (!std::isfinite(norm_sq) || norm_sq < 1e-12f)
        {
            ++invalid_normal_count;
            continue;
        }

        const float inv_norm = 1.0f / std::sqrt(norm_sq);
        PointIN p;
        p.x = pt.x;
        p.y = pt.y;
        p.z = pt.z;
        p.intensity = pt.intensity;
        p.normal_x = n.normal_x * inv_norm;
        p.normal_y = n.normal_y * inv_norm;
        p.normal_z = n.normal_z * inv_norm;
        normal_cloud->points.emplace_back(p);
    }

    normal_cloud->width = static_cast<uint32_t>(normal_cloud->size());
    normal_cloud->height = 1;
    normal_cloud->is_dense = true;
    return invalid_normal_count;
}

//体素滤波
void voxelfilter(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud, float leaf)
{
    pcl::VoxelGrid<PointI>::Ptr voxel_filter(new pcl::VoxelGrid<PointI>);
    voxel_filter->setInputCloud(inputcloud);
    voxel_filter->setLeafSize(leaf, leaf, leaf);
    voxel_filter->filter(*outputcloud);
    ROS_INFO("voxel filter finish!outputcloud:%zu\n", outputcloud->size());
}

//利用cuda的体素滤波，效果感觉不好
// void cuda_filter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,float leaf)
// {
//     cudaStream_t stream=NULL;
//     cudaStreamCreate(&stream);

//     unsigned int nCount=inputcloud->width*inputcloud->height;
//     float *inputdata=(float *)inputcloud->points.data();

//     outputcloud->height=1;
//     outputcloud->width=nCount;
//     outputcloud->points.resize(outputcloud->width*outputcloud->height);

//     float *outputdata=(float *)outputcloud->points.data();
//     memset(outputdata,0,sizeof(float)*4*nCount);

//     float *input=NULL;
//     cudaMallocManaged(&input,sizeof(float)*4*nCount,cudaMemAttachHost);
//     cudaStreamAttachMemAsync(stream,input);
//     cudaMemcpyAsync(input,inputdata,sizeof(float)*4*nCount,cudaMemcpyHostToDevice,stream);
//     cudaStreamSynchronize(stream);

//     float *output=NULL;
//     cudaMallocManaged(&output,sizeof(float)*4*nCount,cudaMemAttachHost);
//     cudaStreamAttachMemAsync(stream,output);
//     cudaStreamSynchronize(stream);

//     cudaFilter filter(stream);
//     FilterType_t type;
//     FilterParam_t setp;

//     ROS_INFO("START FOR VOXEL FILTER!");
//     unsigned int countleft=0;

//     ROS_INFO("leaf:%.2f\n",leaf);
//     memset(outputdata,0,sizeof(float)*4*nCount);
//     type=VOXELGRID;
//     setp.type=type;
//     setp.voxelX=leaf;
//     setp.voxelY=leaf;
//     setp.voxelZ=leaf;
//     filter.set(setp);

//     cudaDeviceSynchronize();
//     filter.filter(output,&countleft,input,nCount);
//     checkCudaErrors(cudaMemcpyAsync(outputdata,output,sizeof(float)*4*countleft,cudaMemcpyDeviceToHost,stream));
//     checkCudaErrors(cudaDeviceSynchronize());

//     outputcloud->width=countleft;
//     outputcloud->height=1;
//     outputcloud->resize(outputcloud->width*outputcloud->height);

//     for(std::size_t i=0;i<outputcloud->size();++i)
//     {
//         outputcloud->points[i].x=outputdata[4*i+0];
//         outputcloud->points[i].y=outputdata[4*i+1];
//         outputcloud->points[i].z=outputdata[4*i+2];
//         outputcloud->points[i].intensity=outputdata[4*i+3];
//     }
//     ROS_INFO("FINISH VOXEL FILTER!LEFT COLOUD:%zu\n",outputcloud->size());

//     cudaFree(input);
//     cudaFree(output);
//     cudaStreamDestroy(stream);
// }

//双边滤波，所需点云的稠密度
//may no use,if you wanne try to use it ,have to pay attention to the type "PointI"
void bilateralfilter(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud, float stddev, float halfsize)
{
    pcl::search::KdTree<PointI>::Ptr tree(new pcl::search::KdTree<PointI>);
    pcl::BilateralFilter<PointI>::Ptr bilateral_filter(new pcl::BilateralFilter<PointI>);
    bilateral_filter->setInputCloud(inputcloud);
    bilateral_filter->setSearchMethod(tree);
    bilateral_filter->setStdDev(stddev);
    bilateral_filter->setHalfSize(halfsize);
    bilateral_filter->filter(*outputcloud);
    ROS_INFO("bilateral filter finish!\n");
}

//均匀滤波
void uniformsampling(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud, float uniform_radius)
{
    pcl::UniformSampling<PointI>::Ptr uniform_filter(new pcl::UniformSampling<PointI>);
    uniform_filter->setInputCloud(inputcloud);
    uniform_filter->setRadiusSearch(uniform_radius);
    uniform_filter->filter(*outputcloud);
    ROS_INFO("uniformsampling filter finish!\n");
}

//直通滤波
void passthroughfilter(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud, float limit_x, float limit_y)
{
    pcl::PassThrough<PointI>::Ptr passthrough_filter(new pcl::PassThrough<PointI>);
    passthrough_filter->setInputCloud(inputcloud);
    passthrough_filter->setFilterFieldName("z");
    passthrough_filter->setFilterLimits(limit_x, limit_y);
    // passthrough_filter->setFilterLimitsNegative(false);
    passthrough_filter->filter(*outputcloud);
    ROS_INFO("passthrough filter finish!\n");
    ROS_INFO("滤波后点云：%zu\n", outputcloud->points.size());
}

//统计滤波
void statisticalfilter(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud, float meank, float stddewmuthresh)
{
    pcl::StatisticalOutlierRemoval<PointI>::Ptr statistical_filter(new pcl::StatisticalOutlierRemoval<PointI>);
    statistical_filter->setInputCloud(inputcloud);
    statistical_filter->setMeanK(meank);
    statistical_filter->setStddevMulThresh(stddewmuthresh);
    statistical_filter->filter(*outputcloud);
    ROS_INFO("statistical filter finish!\n");
}

//半径滤波
void radiusfilter(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud, double radius, float inradius)
{
    pcl::RadiusOutlierRemoval<PointI>::Ptr radius_filter(new pcl::RadiusOutlierRemoval<PointI>);
    radius_filter->setInputCloud(inputcloud);
    radius_filter->setRadiusSearch(radius);
    radius_filter->setMinNeighborsInRadius(inradius);
    radius_filter->setKeepOrganized(false);
    radius_filter->filter(*outputcloud);
    ROS_INFO("radius filter finish!\n");
    ROS_INFO("滤波后点云：%zu\n", outputcloud->points.size());

    if (debug_dump_intermediate)
    {
        const std::string debug_file = joinpath(debug_dump_path, "GlobalMap.radius_filtered.pcd");
        pcl::io::savePCDFileBinary(debug_file, *outputcloud);
        ROS_INFO("debug dump saved: %s", debug_file.c_str());
    }
}

//条件滤波
void conditionalfilter(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud)
{
    pcl::ConditionAnd<PointI>::Ptr condition_range(new pcl::ConditionAnd<PointI>());
    condition_range->addComparison(pcl::FieldComparison<PointI>::ConstPtr(new pcl::FieldComparison<PointI>("z", pcl::ComparisonOps::GT, 0.0)));
    condition_range->addComparison(pcl::FieldComparison<PointI>::ConstPtr(new pcl::FieldComparison<PointI>("z", pcl::ComparisonOps::LT, 0.8)));
    pcl::ConditionalRemoval<PointI> condition_filter;
    condition_filter.setCondition(condition_range);
    condition_filter.setInputCloud(inputcloud);
    condition_filter.setKeepOrganized(true);
    condition_filter.filter(*outputcloud);
    ROS_INFO("condition filter finish!\n");
    // condition_filter->setInputCloud(inputcloud);
}

//csf滤波
void csffilter(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud, float resolution,
               float threshold, float rigidness, float time_step)
{
    std::vector<csf::Point> csf_points;
    for (const auto &p : inputcloud->points)
    {
        csf_points.emplace_back(p.x, p.y, p.z);
    }
    CSF csf_fliter;
    csf_fliter.setPointCloud(csf_points);
    csf_fliter.params.bSloopSmooth = false; //布料是否使用平滑处理。开启后可以减少噪声，但可能会导致地面细节丢失
    csf_fliter.params.cloth_resolution = resolution;
    csf_fliter.params.rigidness = rigidness;
    csf_fliter.params.time_step = time_step;
    csf_fliter.params.class_threshold = threshold;

    std::vector<int> groud_indices, non_groud_indices;
    csf_fliter.do_filtering(groud_indices, non_groud_indices);

    for (int index : groud_indices)
    {
        pcl::PointXYZI point;
        point.x = inputcloud->points[index].x;
        point.y = inputcloud->points[index].y;
        point.z = inputcloud->points[index].z;
        point.intensity = 0.0f;
        outputcloud->points.emplace_back(point);
    }

    for (int index : non_groud_indices)
    {
        pcl::PointXYZI point;
        point.x = inputcloud->points[index].x;
        point.y = inputcloud->points[index].y;
        point.z = inputcloud->points[index].z;
        point.intensity = 1.0f;
        outputcloud->points.emplace_back(point);
    }

    ROS_INFO("CSF filter finish!");
}

//最小二乘平滑处理
void mls_smoothing(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointI>::Ptr &outputcloud,
                   pcl::search::KdTree<PointI>::Ptr kdtree, double mlsradius)
{
    pcl::MovingLeastSquares<PointI, PointI>::Ptr mls(new pcl::MovingLeastSquares<PointI, PointI>);
    mls->setComputeNormals(false); //是否计算法线,贪婪三角那算法线，这里就不用了
    mls->setInputCloud(inputcloud);
    mls->setSearchMethod(kdtree);
    mls->setSearchRadius(mlsradius);
    mls->setPolynomialOrder(2); //二阶拟合

    const unsigned int hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const int used_threads = mls_threads > 0 ? mls_threads : static_cast<int>(hw_threads);
    mls->setNumberOfThreads(used_threads);

    // mls->setUpsamplingMethod(pcl::MovingLeastSquares<PointI, PointI>::SAMPLE_LOCAL_PLANE);
    // mls->setUpsamplingRadius(mlsradius * 0.5);  // 上采样半径
    // mls->setUpsamplingStepSize(mlsradius * 0.3); // 步长
    // mls->setPointDensity(static_cast<int>(1.0 / (mlsradius * mlsradius)));

    mls->process(*outputcloud);
    ROS_INFO("moving least squares finish!\n");
    ROS_INFO("滤波后点云：%zu\n", outputcloud->points.size());
}

//贪婪三角投影三角化
void tranglemesh(pcl::PointCloud<PointI>::Ptr &inputcloud, pcl::PointCloud<PointT>::Ptr &point_xyz, pcl::search::KdTree<PointT>::Ptr &tkdtree, pcl::search::KdTree<PointIN>::Ptr &tntree,
                 pcl::PointCloud<PointN>::Ptr &cpu_normals, pcl::PointCloud<PointIN>::Ptr &normal_cloud, int Ksearch, float Mu, int nearneighbor, double gp3radius)
{
    if (!inputcloud || inputcloud->empty())
    {
        ROS_ERROR("input cloud is empty, skip triangulation.");
        return;
    }

    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::ratio<1, 1000>> time_span =
        std::chrono::duration_cast<std::chrono::duration<double, std::ratio<1, 1000>>>(t2 - t1);
    std::chrono::duration<double, std::ratio<1, 1000>> time_span2 =
        std::chrono::duration_cast<std::chrono::duration<double, std::ratio<1, 1000>>>(t3 - t2);
    t1 = std::chrono::steady_clock::now();

    point_xyz->clear();
    point_xyz->points.resize(inputcloud->size());
    point_xyz->width = static_cast<uint32_t>(inputcloud->size());
    point_xyz->height = 1;
    point_xyz->is_dense = inputcloud->is_dense;

    cpu_normals->points.resize(inputcloud->size());
    cpu_normals->width = static_cast<uint32_t>(inputcloud->size());
    cpu_normals->height = 1;
    cpu_normals->is_dense = false;

#pragma omp parallel for num_threads(8)
    for (size_t i = 0; i < inputcloud->size(); ++i)
    {
        const auto &pt = inputcloud->points[i];
        point_xyz->points[i] = PointT(pt.x, pt.y, pt.z);
    }

    const double mean_spacing = estimatemeanspacing(point_xyz, tkdtree, static_cast<std::size_t>(spacing_sample_points));
    int tuned_ksearch = std::max(10, Ksearch);
    int tuned_nearneighbor = std::max(20, nearneighbor);
    double tuned_mu = std::max(0.8, static_cast<double>(Mu));
    double tuned_gp3radius = gp3radius;
    double tuned_normal_radius = normal_radius;

    if (auto_tune && mean_spacing > 0.0)
    {
        const double auto_normal = std::max(2.5 * mean_spacing, 0.01);
        const double auto_gp3 = std::max(3.5 * mean_spacing, auto_normal * 1.2);
        const double min_gp3 = 1.8 * mean_spacing;
        const double max_gp3 = 10.0 * mean_spacing;

        tuned_ksearch = std::max(20, std::min(Ksearch, 80));
        tuned_nearneighbor = std::max(80, std::min(nearneighbor, 220));
        tuned_mu = std::min(std::max(static_cast<double>(Mu), 1.5), 4.0);
        tuned_normal_radius = tuned_normal_radius <= 0.0 ? auto_normal : tuned_normal_radius;
        tuned_gp3radius = tuned_gp3radius <= 0.0 ? auto_gp3 : std::min(std::max(tuned_gp3radius, min_gp3), max_gp3);
    }
    else
    {
        tuned_normal_radius = tuned_normal_radius <= 0.0 ? std::max(gp3radius * 0.5, 0.01) : tuned_normal_radius;
    }

    ROS_INFO("triangulation params | spacing=%.4f normal_radius=%.4f gp3radius=%.4f ksearch=%d mu=%.2f nn=%d",
             mean_spacing, tuned_normal_radius, tuned_gp3radius, tuned_ksearch, tuned_mu, tuned_nearneighbor);

    pcl::gpu::NormalEstimation::PointCloud estimation_gpu_cloud;
    estimation_gpu_cloud.upload(point_xyz->points); //上传点云到gpu的内存
    pcl::gpu::NormalEstimation gpu_normal_estimation;
    gpu_normal_estimation.setInputCloud(estimation_gpu_cloud);
    gpu_normal_estimation.setRadiusSearch(static_cast<float>(tuned_normal_radius), tuned_ksearch);

    pcl::gpu::NormalEstimation::Normals normals; //创造一个gpu类的法线类型
    gpu_normal_estimation.compute(normals);

    std::vector<pcl::gpu::Octree::PointType> host_normals;
    normals.download(host_normals);

    const std::size_t shared_size = std::min(inputcloud->size(), host_normals.size());
#pragma omp parallel for num_threads(8)
    for (size_t i = 0; i < shared_size; ++i)
    {
        cpu_normals->points[i].normal_x = host_normals[i].x;
        cpu_normals->points[i].normal_y = host_normals[i].y;
        cpu_normals->points[i].normal_z = host_normals[i].z;
    }

    for (std::size_t i = shared_size; i < inputcloud->size(); ++i)
    {
        cpu_normals->points[i].normal_x = std::numeric_limits<float>::quiet_NaN();
        cpu_normals->points[i].normal_y = std::numeric_limits<float>::quiet_NaN();
        cpu_normals->points[i].normal_z = std::numeric_limits<float>::quiet_NaN();
    }

    const std::size_t invalid_normals = buildnormalcloud(inputcloud, cpu_normals, normal_cloud);
    ROS_INFO("normal cloud ready: %zu points (invalid normals dropped: %zu)", normal_cloud->size(), invalid_normals);

    if (normal_cloud->size() < 3)
    {
        ROS_ERROR("valid points for triangulation are too few: %zu", normal_cloud->size());
        return;
    }

    t2 = std::chrono::steady_clock::now();
    tntree->setInputCloud(normal_cloud);
    tntree->setSortedResults(false);

    pcl::GreedyProjectionTriangulation<PointIN>::Ptr gp3(new pcl::GreedyProjectionTriangulation<PointIN>);
    pcl::PolygonMesh triangles;

    gp3->setMu(tuned_mu);
    gp3->setSearchRadius(tuned_gp3radius);
    gp3->setMaximumNearestNeighbors(tuned_nearneighbor);
    gp3->setMaximumSurfaceAngle(M_PI / 3); //60°
    gp3->setMinimumAngle(M_PI / 36);
    gp3->setMaximumAngle(2 * M_PI / 3);
    gp3->setNormalConsistency(false);

    gp3->setInputCloud(normal_cloud);
    gp3->setSearchMethod(tntree);
    gp3->reconstruct(triangles);

    t3 = std::chrono::steady_clock::now();
    pcl::io::savePLYFile(save_path + "GlobalMap" + save_backname, triangles);
    ROS_INFO("finish to translte pcd to tranglemesh!");

    time_span = std::chrono::duration_cast<std::chrono::duration<double, std::ratio<1, 1000>>>(t2 - t1);
    time_span2 = std::chrono::duration_cast<std::chrono::duration<double, std::ratio<1, 1000>>>(t3 - t2);
    ROS_INFO("normal time(ms)=%.2f, mesh time(ms)=%.2f", time_span.count(), time_span2.count());
}

int main(int argc, char *argv[])
{
    setlocale(LC_ALL, "");
    ros::init(argc, argv, "tranglemesh_gpu");
    ros::NodeHandle nh;

    nh.param("/modol_int", modol_int, static_cast<int>('r'));
    nh.param("/file_directory", file_directory, std::string("/home/whj/ch_files/auto_driver/map/lio_sam_map/"));
    nh.param("/save_path", save_path, std::string("/home/whj/ch_files/auto_driver/map/lio_sam_map/"));
    nh.param("/mlsradius", mlsradius, 0.03);
    nh.param("/downlimits", downlimits, 0.3f);
    nh.param("/uplimits", uplimits, 2.0f);
    nh.param("/radius", radius, 0.1);
    nh.param("/inradius", inradius, 10.0f);
    nh.param("/leaf", leaf, 0.1f);
    nh.param("/meank", meank, 50.0f);
    nh.param("/stddewmuthresh", stddewmuthresh, 1.0f);
    nh.param("/resolution", resolution, 1.0f);
    nh.param("/threshold", threshold, 3.0f);
    nh.param("/rigidness", rigidness, 0.5f);
    nh.param("/time_step", time_step, 0.65f);
    nh.param("/ksearch", ksearch, 20);
    nh.param("/Mu", Mu, 2.5);
    nh.param("/nearneighbor", nearneighbor, 100);
    nh.param("/gp3radius", gp3radius, 0.2);
    nh.param("/dim", dim, 2);
    nh.param("/normal_radius", normal_radius, -1.0);
    nh.param("/auto_tune", auto_tune, true);
    nh.param("/debug_dump_intermediate", debug_dump_intermediate, false);
    nh.param("/debug_dump_path", debug_dump_path, save_path);
    nh.param("/mls_threads", mls_threads, 0);
    nh.param("/spacing_sample_points", spacing_sample_points, 20000);

    if (debug_dump_path.empty())
    {
        debug_dump_path = save_path;
    }

    pcl::PointCloud<PointI>::Ptr cloud(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointI>::Ptr first_cloud_filter(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointI>::Ptr halfone_cloud_filter(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointI>::Ptr second_cloud_filter(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointT>::Ptr point_xyz(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointI>::Ptr mls_cloud(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointN>::Ptr normal(new pcl::PointCloud<PointN>);
    pcl::PointCloud<PointIN>::Ptr normal_cloud(new pcl::PointCloud<PointIN>);
    pcl::search::KdTree<PointI>::Ptr tree1(new pcl::search::KdTree<PointI>);
    pcl::search::KdTree<PointT>::Ptr tree2(new pcl::search::KdTree<PointT>);
    pcl::search::KdTree<PointIN>::Ptr tree3(new pcl::search::KdTree<PointIN>);

    //校验传入的pcd文件是否存在
    // pcl::io::loadPCDFile(file_directory+"GlobalMap"+read_backname,*cloud);只需调用一次
    if ((pcl::io::loadPCDFile(file_directory + "GlobalMap" + read_backname, *cloud)) == -1)
    {
        ROS_INFO("couldn`t read the pcd file,please cheak the path!\n");
        return -1;
    }

    ROS_INFO("滤波前点云数量：%zu\n", cloud->points.size());

    if (cloud->points.size() > 4e6)
    {
        modol = static_cast<char>('r');
    }
    else
    {
        modol = static_cast<char>(modol_int);
    }
    // modol=static_cast<char>(modol_int);
    std::string cmd = "-" + std::string(1, modol);

    //分配滤波算法，对于无序点云的滤波,具体参数再说
    if (strcmp(cmd.c_str(), "-r") == 0) //-r表示直通滤波+半径滤波的组合
    {
        passthroughfilter(cloud, first_cloud_filter, downlimits, uplimits);
        radiusfilter(first_cloud_filter, second_cloud_filter, radius, inradius);
    }
    else if (strcmp(cmd.c_str(), "-c") == 0) //-c表示体素滤波与统计滤波的组合
    {
        voxelfilter(cloud, first_cloud_filter, leaf);
        statisticalfilter(first_cloud_filter, second_cloud_filter, meank, stddewmuthresh);
    }
    else if (strcmp(cmd.c_str(), "-t") == 0) //-t表示半径滤波与统计滤波的组合
    {
        radiusfilter(cloud, first_cloud_filter, radius, inradius);
        statisticalfilter(first_cloud_filter, second_cloud_filter, meank, stddewmuthresh);
    }
    else if (strcmp(cmd.c_str(), "-p") == 0) //-p表示半径滤波与体素滤波的组合
    {
        voxelfilter(cloud, first_cloud_filter, leaf);
        radiusfilter(first_cloud_filter, second_cloud_filter, radius, inradius);
    }
    else if (strcmp(cmd.c_str(), "-s") == 0) //csf、体素、半径滤波
    {
        voxelfilter(cloud, first_cloud_filter, leaf);
        radiusfilter(first_cloud_filter, halfone_cloud_filter, radius, inradius);
        csffilter(halfone_cloud_filter, second_cloud_filter, resolution, threshold, rigidness, time_step);
    }
    else //校验是否传入了选择滤波组合的指令
    {
        ROS_INFO("error to load the command!,please check the paramsfiles!");
        return -1;
    }

    //对滤波后的点云数据进行最小二乘平滑处理
    mls_smoothing(second_cloud_filter, mls_cloud, tree1, mlsradius);

    //使用贪婪三角投影三角化点云地图
    tranglemesh(mls_cloud, point_xyz, tree2, tree3, normal, normal_cloud, ksearch, Mu, nearneighbor, gp3radius);

    return 0;
}
