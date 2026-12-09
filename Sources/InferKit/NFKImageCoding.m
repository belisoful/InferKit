//
//  NFKImageCoding.m
//  InferKit
//

#import <InferKit/NFKImageCoding.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#import <stdatomic.h>

static _Atomic NSInteger NFKImageCodingColorReading = NFKImageColorReadingMatched;

@interface NFKImageCoding ()
+ (nullable CGImageRef)CGImageFromPixelBuffer:(CVPixelBufferRef)pixelBuffer CF_RETURNS_RETAINED;
+ (nullable CGImageRef)CGImageFromConvertedPixelBuffer:(CVPixelBufferRef)pixelBuffer CF_RETURNS_RETAINED;
+ (nullable CGImageRef)packedCopyOfImage:(CGImageRef)image CF_RETURNS_RETAINED;
+ (nullable CGImageRef)uprightCopyOfImage:(CGImageRef)image
							  orientation:(CGImagePropertyOrientation)orientation CF_RETURNS_RETAINED;
+ (CGImageRef)storedSamplesOfImage:(CGImageRef)image CF_RETURNS_RETAINED;
+ (nullable CGImageRef)CGImageFromTexture:(id<MTLTexture>)texture CF_RETURNS_RETAINED;
+ (nullable CGImageRef)CGImageWithBytes:(NSData *)bytes
								  width:(size_t)width
								 height:(size_t)height
							bytesPerRow:(size_t)bytesPerRow
							 bitmapInfo:(CGBitmapInfo)bitmapInfo CF_RETURNS_RETAINED;
@end

@implementation NFKImageCoding

+ (NFKImageColorReading)colorReading
{
	return (NFKImageColorReading)atomic_load(&NFKImageCodingColorReading);
}

+ (void)setColorReading:(NFKImageColorReading)colorReading
{
	atomic_store(&NFKImageCodingColorReading, (NSInteger)colorReading);
}

#pragma mark Encoding

+ (nullable NSData *)PNGDataForImage:(id)image
{
	CGImageRef cgImage = [self CGImageForImage:image];
	if (cgImage == NULL) {
		return nil;
	}
	NSMutableData *data = [NSMutableData data];
	CGImageDestinationRef destination = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)data,
																		 (__bridge CFStringRef)@"public.png", 1, NULL);
	if (destination == NULL) {
		CGImageRelease(cgImage);
		return nil;
	}
	CGImageDestinationAddImage(destination, cgImage, NULL);
	BOOL written = CGImageDestinationFinalize(destination);
	CFRelease(destination);
	CGImageRelease(cgImage);
	return written ? data : nil;
}

+ (nullable NSString *)dataURLForImage:(id)image
{
	NSData *png = [self PNGDataForImage:image];
	if (png == nil) {
		return nil;
	}
	return [@"data:image/png;base64," stringByAppendingString:[png base64EncodedStringWithOptions:0]];
}

+ (nullable CGImageRef)CGImageForImage:(id)image
{
	if (image == nil) {
		return NULL;
	}
	if ([image conformsToProtocol:@protocol(MTLTexture)]) {
		return [self CGImageFromTexture:(id<MTLTexture>)image];
	}
	CFTypeID type = CFGetTypeID((__bridge CFTypeRef)image);
	if (type == CGImageGetTypeID()) {
		return CGImageRetain((__bridge CGImageRef)image);
	}
	if (type == CVPixelBufferGetTypeID()) {
		return [self CGImageFromPixelBuffer:(__bridge CVPixelBufferRef)image];
	}
	return NULL;
}

// The pixel buffer is copied out under its lock, since the CGImage may outlive the buffer.
+ (nullable CGImageRef)CGImageFromPixelBuffer:(CVPixelBufferRef)pixelBuffer
{
	OSType format = CVPixelBufferGetPixelFormatType(pixelBuffer);
	CGBitmapInfo bitmapInfo;
	if (format == kCVPixelFormatType_32BGRA) {
		bitmapInfo = kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst;
	} else if (format == kCVPixelFormatType_32RGBA) {
		bitmapInfo = kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast;
	} else if ([self convertsPixelFormat:format]) {
		return [self CGImageFromConvertedPixelBuffer:pixelBuffer];
	} else {
		return NULL;
	}
	if (CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
		return NULL;
	}
	size_t width = CVPixelBufferGetWidth(pixelBuffer);
	size_t height = CVPixelBufferGetHeight(pixelBuffer);
	size_t bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer);
	NSData *bytes = [NSData dataWithBytes:CVPixelBufferGetBaseAddress(pixelBuffer) length:bytesPerRow * height];
	CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
	return [self CGImageWithBytes:bytes width:width height:height bytesPerRow:bytesPerRow bitmapInfo:bitmapInfo];
}

+ (BOOL)convertsPixelFormat:(OSType)format
{
	return format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
		|| format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
}

// VideoToolbox's image may keep reading the buffer, so its pixels are drawn into a bitmap of their own.
+ (nullable CGImageRef)CGImageFromConvertedPixelBuffer:(CVPixelBufferRef)pixelBuffer
{
	CGImageRef converted = NULL;
	if (VTCreateCGImageFromCVPixelBuffer(pixelBuffer, NULL, &converted) != noErr || converted == NULL) {
		return NULL;
	}
	CGImageRef copy = [self packedCopyOfImage:converted];
	CGImageRelease(converted);
	return copy;
}

+ (nullable CGImageRef)packedCopyOfImage:(CGImageRef)image
{
	size_t width = CGImageGetWidth(image);
	size_t height = CGImageGetHeight(image);
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, width, height, 8, 0, colorSpace,
												 kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	if (context == NULL) {
		return NULL;
	}
	CGContextDrawImage(context, CGRectMake(0, 0, width, height), image);
	CGImageRef copy = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	return copy;
}

// A texture carries no alpha mode of its own; its color reads as straight.
+ (nullable CGImageRef)CGImageFromTexture:(id<MTLTexture>)texture
{
	CGBitmapInfo bitmapInfo;
	switch (texture.pixelFormat) {
		case MTLPixelFormatBGRA8Unorm:
		case MTLPixelFormatBGRA8Unorm_sRGB:
			bitmapInfo = kCGBitmapByteOrder32Little | kCGImageAlphaFirst;
			break;
		case MTLPixelFormatRGBA8Unorm:
		case MTLPixelFormatRGBA8Unorm_sRGB:
			bitmapInfo = kCGBitmapByteOrder32Big | kCGImageAlphaLast;
			break;
		default:
			return NULL;
	}
	size_t width = texture.width;
	size_t height = texture.height;
	size_t bytesPerRow = width * 4;
	NSMutableData *bytes = [NSMutableData dataWithLength:bytesPerRow * height];
	[texture getBytes:bytes.mutableBytes bytesPerRow:bytesPerRow
		   fromRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0];
	return [self CGImageWithBytes:bytes width:width height:height bytesPerRow:bytesPerRow bitmapInfo:bitmapInfo];
}

+ (nullable CGImageRef)CGImageWithBytes:(NSData *)bytes
								  width:(size_t)width
								 height:(size_t)height
							bytesPerRow:(size_t)bytesPerRow
							 bitmapInfo:(CGBitmapInfo)bitmapInfo
{
	CGDataProviderRef provider = CGDataProviderCreateWithCFData((__bridge CFDataRef)bytes);
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGImageRef image = CGImageCreate(width, height, 8, 32, bytesPerRow, colorSpace, bitmapInfo,
									 provider, NULL, false, kCGRenderingIntentDefault);
	CGColorSpaceRelease(colorSpace);
	CGDataProviderRelease(provider);
	return image;
}

#pragma mark Decoding

+ (nullable CGImageRef)CGImageWithImageData:(NSData *)data
{
	CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL);
	if (source == NULL) {
		return NULL;
	}
	CGImageRef stored = CGImageSourceCreateImageAtIndex(source, 0, NULL);
	NSDictionary *properties = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, NULL));
	CFRelease(source);
	if (stored == NULL) {
		return NULL;
	}
	if (self.colorReading == NFKImageColorReadingStored) {
		CGImageRef retagged = [self storedSamplesOfImage:stored];
		CGImageRelease(stored);
		stored = retagged;
	}
	NSNumber *orientation = properties[(__bridge NSString *)kCGImagePropertyOrientation];
	BOOL turned = [orientation isKindOfClass:NSNumber.class]
		&& orientation.integerValue > kCGImagePropertyOrientationUp
		&& orientation.integerValue <= kCGImagePropertyOrientationLeft;
	if (!turned) {
		return stored;
	}
	CGImageRef upright = [self uprightCopyOfImage:stored orientation:(CGImagePropertyOrientation)orientation.integerValue];
	CGImageRelease(stored);
	return upright;
}

// Gray gamma 2.2 is the gray space that draws into RGB unchanged. An indexed, CMYK, or Lab image keeps
// its space, since its samples are not RGB or gray values to read as stored.
+ (CGImageRef)storedSamplesOfImage:(CGImageRef)image
{
	CGColorSpaceModel model = CGColorSpaceGetModel(CGImageGetColorSpace(image));
	CFStringRef name = model == kCGColorSpaceModelRGB ? kCGColorSpaceSRGB
		: (model == kCGColorSpaceModelMonochrome ? kCGColorSpaceGenericGrayGamma2_2 : NULL);
	if (name == NULL) {
		return CGImageRetain(image);
	}
	CGColorSpaceRef space = CGColorSpaceCreateWithName(name);
	CGImageRef retagged = space != NULL ? CGImageCreateCopyWithColorSpace(image, space) : NULL;
	CGColorSpaceRelease(space);
	return retagged != NULL ? retagged : CGImageRetain(image);
}

// The pixels are moved whole, so an upright copy holds the stored samples exactly: no resampling, no
// color matching, and straight alpha stays straight. A layout whose pixels are not whole bytes is
// drawn into packed BGRA first.
+ (nullable CGImageRef)uprightCopyOfImage:(CGImageRef)image orientation:(CGImagePropertyOrientation)orientation
{
	size_t bitsPerPixel = CGImageGetBitsPerPixel(image);
	size_t width = CGImageGetWidth(image);
	size_t height = CGImageGetHeight(image);
	size_t bytesPerRow = CGImageGetBytesPerRow(image);
	size_t bytesPerPixel = bitsPerPixel / 8;
	NSData *stored = bitsPerPixel > 0 && bitsPerPixel % 8 == 0
		? CFBridgingRelease(CGDataProviderCopyData(CGImageGetDataProvider(image))) : nil;
	BOOL whole = stored != nil && width > 0 && height > 0 && bytesPerRow >= width * bytesPerPixel
		&& stored.length >= bytesPerRow * (height - 1) + width * bytesPerPixel;
	if (!whole) {
		CGImageRef packed = [self packedCopyOfImage:image];
		BOOL packedIsWhole = packed != NULL && CGImageGetBitsPerPixel(packed) == 32;
		CGImageRef upright = packedIsWhole ? [self uprightCopyOfImage:packed orientation:orientation] : NULL;
		CGImageRelease(packed);
		return upright;
	}

	BOOL transposed = orientation >= kCGImagePropertyOrientationLeftMirrored;
	size_t uprightWidth = transposed ? height : width;
	size_t uprightHeight = transposed ? width : height;
	size_t uprightBytesPerRow = uprightWidth * bytesPerPixel;
	NSMutableData *upright = [NSMutableData dataWithLength:uprightBytesPerRow * uprightHeight];
	const uint8_t *source = stored.bytes;
	uint8_t *destination = upright.mutableBytes;
	for (size_t row = 0; row < uprightHeight; row++) {
		for (size_t column = 0; column < uprightWidth; column++) {
			size_t storedColumn = column;
			size_t storedRow = row;
			switch (orientation) {
				case kCGImagePropertyOrientationUpMirrored:		storedColumn = width - 1 - column; break;
				case kCGImagePropertyOrientationDown:			storedColumn = width - 1 - column; storedRow = height - 1 - row; break;
				case kCGImagePropertyOrientationDownMirrored:	storedRow = height - 1 - row; break;
				case kCGImagePropertyOrientationLeftMirrored:	storedColumn = row; storedRow = column; break;
				case kCGImagePropertyOrientationRight:			storedColumn = row; storedRow = height - 1 - column; break;
				case kCGImagePropertyOrientationRightMirrored:	storedColumn = width - 1 - row; storedRow = height - 1 - column; break;
				case kCGImagePropertyOrientationLeft:			storedColumn = width - 1 - row; storedRow = column; break;
				default:										break;
			}
			memcpy(destination + row * uprightBytesPerRow + column * bytesPerPixel,
				   source + storedRow * bytesPerRow + storedColumn * bytesPerPixel, bytesPerPixel);
		}
	}

	CGDataProviderRef provider = CGDataProviderCreateWithCFData((__bridge CFDataRef)upright);
	CGImageRef turned = CGImageCreate(uprightWidth, uprightHeight, CGImageGetBitsPerComponent(image), bitsPerPixel,
									  uprightBytesPerRow, CGImageGetColorSpace(image), CGImageGetBitmapInfo(image),
									  provider, CGImageGetDecode(image), CGImageGetShouldInterpolate(image),
									  CGImageGetRenderingIntent(image));
	CGDataProviderRelease(provider);
	return turned;
}

+ (nullable CVPixelBufferRef)pixelBufferWithImageData:(NSData *)data
{
	CGImageRef image = [self CGImageWithImageData:data];
	if (image == NULL) {
		return NULL;
	}
	CVPixelBufferRef pixelBuffer = [self pixelBufferWithCGImage:image];
	CGImageRelease(image);
	return pixelBuffer;
}

+ (nullable CVPixelBufferRef)pixelBufferWithCGImage:(CGImageRef)image
{
	size_t width = CGImageGetWidth(image);
	size_t height = CGImageGetHeight(image);
	NSDictionary *attributes = @{ (__bridge NSString *)kCVPixelBufferCGImageCompatibilityKey: @YES,
								  (__bridge NSString *)kCVPixelBufferCGBitmapContextCompatibilityKey: @YES,
								  (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{} };
	CVPixelBufferRef pixelBuffer = NULL;
	if (CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
							(__bridge CFDictionaryRef)attributes, &pixelBuffer) != kCVReturnSuccess) {
		return NULL;
	}
	CVPixelBufferLockBaseAddress(pixelBuffer, 0);
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(CVPixelBufferGetBaseAddress(pixelBuffer), width, height, 8,
												 CVPixelBufferGetBytesPerRow(pixelBuffer), colorSpace,
												 kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	if (context != NULL) {
		// A new buffer's memory is not guaranteed zeroed, and a transparent image draws over it.
		CGContextClearRect(context, CGRectMake(0, 0, width, height));
		CGContextDrawImage(context, CGRectMake(0, 0, width, height), image);
		CGContextRelease(context);
	}
	CGColorSpaceRelease(colorSpace);
	CVPixelBufferUnlockBaseAddress(pixelBuffer, 0);
	if (context == NULL) {
		CVPixelBufferRelease(pixelBuffer);
		return NULL;
	}
	return pixelBuffer;
}

@end
